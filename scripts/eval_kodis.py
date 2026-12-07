#!/usr/bin/env python
r"""KODIS real-data evaluation: trait recovery on negotiation transcripts.

Measures the gain in R² from adding an encoder's features on top of a
confound-only baseline when predicting each SVI / DFH trait.

Usage:
    python scripts/eval_kodis.py \
        --kodis-data data/KODIS/kodis_negotiations.parquet \
        --checkpoint path/to/social_jepa_best_encoding_r2.pt \
        --output kodis_results_seed42.json --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.kodis import (
    SVI_COLS,
    DFH_COLS,
    SVI_TO_LID_MAPPING,
    _extract_trait_arrays,
    build_confound_features,
    evaluate_all_methods,
    extract_decision_points,
    load_kodis_from_parquet,
)
from social_jepa.model import SocialJEPA
from social_jepa.real_data_eval import (
    align_feature_dims,
    evaluate_continuous_method,
    _fit_continuous_confound,
    encode_backbone_only,
    encode_decision_points,
    encode_with_simcse,
)
from social_jepa.utils import resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_kodis")


def load_model(ckpt_path: Path, device: str) -> SocialJEPA:
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    proj_weight = model_state["encoder.projection.weight"]
    d_s = proj_weight.shape[0]
    model = SocialJEPA(backbone_name="roberta-base", d_s=d_s)
    model.load_state_dict(model_state, strict=False)
    model = model.to(device)
    model.eval()
    logger.info(f"Loaded model (d_s={d_s}) from {ckpt_path}")
    return model


def print_continuous_table(results: dict, task_name: str):
    """Print per-target ΔR² results as a formatted table."""
    all_targets = set()
    for method_results in results.values():
        all_targets.update(method_results.keys())

    for target in sorted(all_targets):
        print(f"\n{'=' * 80}")
        print(f"{task_name}: {target}")
        print("=" * 80)
        print(f"{'Method':<25s} {'dR2':>8s} {'95% CI':>20s} {'R2_c':>8s} {'R2_comb':>10s}")
        print("-" * 80)

        items = []
        for name, method_results in results.items():
            if target in method_results:
                items.append((name, method_results[target]))

        for name, r in sorted(items, key=lambda x: -x[1].delta_r2):
            ci_lo, ci_hi = r.bootstrap_ci_r2
            print(
                f"{name:<25s} {r.delta_r2:+8.4f} "
                f"[{ci_lo:+.4f}, {ci_hi:+.4f}] "
                f"{r.r2_confound:8.4f} {r.r2_combined:10.4f}"
            )


def main():
    parser = argparse.ArgumentParser(description="KODIS evaluation for Social-JEPA")
    parser.add_argument(
        "--kodis-data", required=True,
        help="Path to kodis_negotiations.parquet",
    )
    parser.add_argument("--checkpoint", required=True, help="Social-JEPA checkpoint")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--min-turn", type=int, default=2,
        help="Minimum turns before first decision point (default: 2)",
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=1000,
        help="Bootstrap iterations for CIs (default: 1000)",
    )
    parser.add_argument(
        "--skip-simcse", action="store_true",
        help="Skip SimCSE encoding (saves VRAM/time)",
    )
    parser.add_argument(
        "--no-human-only-traits", dest="human_only_traits", action="store_false",
        help="Use all negotiations for trait recovery (default: human-human only)",
    )
    parser.add_argument("--output", default="",
                        help="Path for results JSON (default: kodis_results[_<run-tag>].json "
                             "in the current directory)")
    parser.add_argument("--run-tag", default="", help="Tag for output file naming")
    parser.add_argument(
        "--turn-depth", action="store_true",
        help="Also run trait recovery stratified by turn depth (early vs late)",
    )
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    t_start = time.perf_counter()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    model = load_model(ckpt_path, args.device)
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    data_path = Path(args.kodis_data)
    if not data_path.exists():
        logger.error(f"Data not found: {data_path}")
        sys.exit(1)

    negotiations = load_kodis_from_parquet(str(data_path))

    train_negs = [n for n in negotiations if n.split == "train"]
    val_negs = [n for n in negotiations if n.split == "val"]
    test_negs = [n for n in negotiations if n.split == "test"]
    logger.info(
        f"Splits: train={len(train_negs)}, val={len(val_negs)}, test={len(test_negs)}"
    )

    # Merge train + val for training features (val not used separately here)
    train_negs_all = train_negs + val_negs

    points_train = extract_decision_points(train_negs_all, min_turn=args.min_turn)
    points_test = extract_decision_points(test_negs, min_turn=args.min_turn)
    logger.info(f"Decision points: train={len(points_train)}, test={len(points_test)}")

    logger.info("\nBuilding confound features...")
    X_confound_train, tfidf = build_confound_features(
        points_train, fit_tfidf=True,
    )
    X_confound_test, _ = build_confound_features(
        points_test, tfidf=tfidf, fit_tfidf=False,
    )

    feature_sets_train = {}
    feature_sets_test = {}

    logger.info("\nEncoding with RoBERTa backbone...")
    feature_sets_train["roberta_backbone"] = encode_backbone_only(
        model, points_train, tokenizer, args.device, args.batch_size,
    )
    feature_sets_test["roberta_backbone"] = encode_backbone_only(
        model, points_test, tokenizer, args.device, args.batch_size,
    )

    if not args.skip_simcse:
        logger.info("\nEncoding with SimCSE-RoBERTa-Large...")
        simcse_bs = max(1, args.batch_size // 2)
        feature_sets_train["simcse"] = encode_with_simcse(
            points_train, device=args.device, batch_size=simcse_bs,
        )
        feature_sets_test["simcse"] = encode_with_simcse(
            points_test, device=args.device, batch_size=simcse_bs,
        )

    logger.info("\nEncoding with Social-JEPA...")
    feature_sets_train["social_jepa"] = encode_decision_points(
        model, points_train, tokenizer, args.device, args.batch_size,
    )
    feature_sets_test["social_jepa"] = encode_decision_points(
        model, points_test, tokenizer, args.device, args.batch_size,
    )

    logger.info(f"\n{'=' * 60}")
    logger.info("Running KODIS trait recovery...")
    logger.info(f"{'=' * 60}")

    trait_results = evaluate_all_methods(
        points_train=points_train,
        points_test=points_test,
        X_confound_train=X_confound_train,
        X_confound_test=X_confound_test,
        feature_sets_train=feature_sets_train,
        feature_sets_test=feature_sets_test,
        n_bootstrap=args.n_bootstrap,
        human_only_traits=args.human_only_traits,
    )

    turn_depth_results = {}
    if args.turn_depth:
        logger.info(f"\n{'=' * 60}")
        logger.info("Running turn-depth stratification...")
        logger.info(f"{'=' * 60}")

        test_turn_idxs = np.array([p.turn_idx for p in points_test])
        median_turn = int(np.median(test_turn_idxs))
        early_mask = test_turn_idxs <= median_turn
        late_mask = test_turn_idxs > median_turn
        logger.info(
            f"Median turn index: {median_turn}, "
            f"early (<=median): {early_mask.sum()}, "
            f"late (>median): {late_mask.sum()}"
        )

        # Use social_jepa + backbone only (skip simcse for speed)
        td_methods = {
            k: v for k, v in feature_sets_train.items()
            if k in ("social_jepa", "roberta_backbone")
        }
        td_methods_test = {
            k: v for k, v in feature_sets_test.items()
            if k in ("social_jepa", "roberta_backbone")
        }

        for stratum_name, mask in [("early", early_mask), ("late", late_mask)]:
            logger.info(f"\n  Stratum: {stratum_name} (n={mask.sum()})")
            pts_test_s = [p for p, m in zip(points_test, mask) if m]
            conf_test_s = X_confound_test[mask]
            feat_test_s = {k: v[mask] for k, v in td_methods_test.items()}

            # PCA-align (fit on full train, apply to stratum)
            dims = [X.shape[1] for X in td_methods.values()]
            target_dim = min(dims) if dims else 64
            aligned_train, aligned_test = align_feature_dims(
                td_methods, feat_test_s, target_dim=target_dim,
            )

            traits_train = _extract_trait_arrays(points_train)
            traits_test = _extract_trait_arrays(pts_test_s)
            cids_test_s = np.array([p.negotiation_id for p in pts_test_s])

            # Human-human negotiations only, whatever --human-only-traits says.
            hh_train = np.array([
                not p.buyer_is_ai and not p.seller_is_ai for p in points_train
            ])
            hh_test = np.array([
                not p.buyer_is_ai and not p.seller_is_ai for p in pts_test_s
            ])

            stratum_results = {}
            for trait_name in SVI_COLS + DFH_COLS:
                yt_train = traits_train[trait_name]
                yt_test = traits_test[trait_name]
                m_train = hh_train & ~np.isnan(yt_train)
                m_test = hh_test & ~np.isnan(yt_test)

                if m_test.sum() < 20:
                    logger.warning(
                        f"    Skipping {trait_name} in {stratum_name}: "
                        f"only {m_test.sum()} valid samples"
                    )
                    continue

                confound_pred, _, _ = _fit_continuous_confound(
                    X_confound_train[m_train], yt_train[m_train],
                    conf_test_s[m_test],
                )

                for method_name in aligned_train:
                    if method_name not in stratum_results:
                        stratum_results[method_name] = {}
                    stratum_results[method_name][trait_name] = evaluate_continuous_method(
                        method_name=method_name,
                        target_name=trait_name,
                        y_train=yt_train[m_train],
                        y_test=yt_test[m_test],
                        X_confound_train=X_confound_train[m_train],
                        X_confound_test=conf_test_s[m_test],
                        X_method_train=aligned_train[method_name][m_train],
                        X_method_test=aligned_test[method_name][m_test],
                        cluster_ids_test=cids_test_s[m_test],
                        n_bootstrap=args.n_bootstrap,
                        confound_pred_test=confound_pred,
                    )

            turn_depth_results[stratum_name] = stratum_results

        print(f"\n{'=' * 80}")
        print("TURN-DEPTH STRATIFICATION: Trait Recovery (dR2)")
        print(f"{'=' * 80}")
        print(f"Median turn index: {median_turn}")
        print(f"Early: turn_idx <= {median_turn}  |  Late: turn_idx > {median_turn}")

        for method in ["social_jepa", "roberta_backbone"]:
            print(f"\n--- {method} ---")
            print(f"{'Trait':<22s} {'Early':>8s} {'Late':>8s} {'Late-Early':>12s} {'LID-Bench':>12s}")
            print("-" * 62)

            for trait in SVI_COLS + DFH_COLS:
                early_r = turn_depth_results.get("early", {}).get(method, {}).get(trait)
                late_r = turn_depth_results.get("late", {}).get(method, {}).get(trait)
                e_val = early_r.delta_r2 if early_r else float("nan")
                l_val = late_r.delta_r2 if late_r else float("nan")
                diff = l_val - e_val
                lid = SVI_TO_LID_MAPPING.get(trait, "---")
                print(
                    f"{trait:<22s} {e_val:+8.4f} {l_val:+8.4f} "
                    f"{diff:+12.4f} {lid:>12s}"
                )

    print_continuous_table(trait_results, "Trait Recovery")

    if "social_jepa" in trait_results:
        print("\nTrait Recovery (Social-JEPA dR2):")
        for trait, r in trait_results["social_jepa"].items():
            lid_dim = SVI_TO_LID_MAPPING.get(trait, "?")
            print(f"  {trait} (~ {lid_dim}): dR2 = {r.delta_r2:+.4f}")

    elapsed = time.perf_counter() - t_start
    print(f"\nTotal time: {elapsed:.0f}s ({elapsed/60:.1f}min)")

    output_path = args.output
    if not output_path:
        tag = f"_{args.run_tag}" if args.run_tag else ""
        output_path = f"kodis_results{tag}.json"

    results_dict = {
        "trait_recovery": {
            m: {t: asdict(r) for t, r in traits.items()}
            for m, traits in trait_results.items()
        },
        "config": {
            "checkpoint": str(args.checkpoint),
            "n_bootstrap": args.n_bootstrap,
            "min_turn": args.min_turn,
            "human_only_traits": args.human_only_traits,
            "skip_simcse": args.skip_simcse,
            "n_train_points": len(points_train),
            "n_test_points": len(points_test),
        },
    }

    if turn_depth_results:
        results_dict["turn_depth"] = {
            "config": {
                "median_turn": int(np.median([p.turn_idx for p in points_test])),
                "n_early": int((np.array([p.turn_idx for p in points_test]) <= int(np.median([p.turn_idx for p in points_test]))).sum()),
                "n_late": int((np.array([p.turn_idx for p in points_test]) > int(np.median([p.turn_idx for p in points_test]))).sum()),
            },
            "strata": {
                stratum: {
                    method: {trait: asdict(r) for trait, r in traits.items()}
                    for method, traits in methods.items()
                }
                for stratum, methods in turn_depth_results.items()
            },
        }

    with open(output_path, "w") as f:
        json.dump(results_dict, f, indent=2)
    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
