#!/usr/bin/env python
r"""Evaluate multi-step prediction R² for saved Social-JEPA checkpoints.

Trains a Ridge probe on encoder embeddings (k=0), then applies the same
frozen probe to predictor rollout outputs at k=1...K. Also reports
embedding-space metrics (cosine similarity, MSE) that are independent
of probe alignment.

Usage:
    # One Social-JEPA run, evaluated as in the paper (ID-test and all five OOD splits):
    python scripts/eval_multistep.py --data-dir data/lid1k_v1 \
        --run-dir data/lid1k_v1/runs/<timestamp>_seed42 --configs ds64_frozenenc \
        --per-alpha-checkpoints --eval-split id_test --ood-splits

    # Finetuned-Rep or ReconWM: point --run-dir at a train_ablation_baselines.py run
    python scripts/eval_multistep.py --data-dir data/lid1k_v1 \
        --run-dir data/lid1k_v1/runs/<timestamp>_ablation_seed42 --configs finetuned_rep_frozen \
        --per-alpha-checkpoints --eval-split id_test --ood-splits

    # One checkpoint for every alpha:
    python scripts/eval_multistep.py --data-dir data/lid1k_v1 --configs ds64_frozenenc \
        --checkpoint-paths path/to/social_jepa_best_encoding_r2.pt --eval-split id_test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from glob import glob
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.dataset import LIDDataset, lid_collate_fn
from social_jepa.model import SocialJEPA
from social_jepa.utils import DYNAMIC_NAMES, DOMAIN_NAMES, NUM_DYNAMIC, NUM_TRAITS, resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_multistep")

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def find_checkpoint(
    data_dir: Path,
    config_name: str,
    tag: str,
    run_dir: Path | None = None,
) -> Path | None:
    """Search run directories for a checkpoint matching config and tag.

    Parameters
    ----------
    data_dir : dataset directory
    config_name : config subfolder name (e.g. "ds64_frozenenc")
    tag : checkpoint tag (e.g. "best_encoding_r2", "best_r2_alpha_100.0")
    run_dir : if provided, search only this specific run directory
    """
    if run_dir is not None:
        base = str(run_dir / "checkpoints" / config_name)
    else:
        base = str(data_dir / "runs" / "*" / "checkpoints" / config_name)

    # Social-JEPA trainer checkpoints
    pattern = base + f"/social_jepa_{tag}.pt"
    matches = sorted(glob(pattern))
    logger.debug(f"find_checkpoint: pattern={pattern} -> {len(matches)} matches")
    if matches:
        return Path(matches[-1])
    # Ablation baseline checkpoints (raw state_dict, e.g. best_encoding_r2.pt)
    pattern2 = base + f"/{tag}.pt"
    matches2 = sorted(glob(pattern2))
    logger.debug(f"find_checkpoint: pattern2={pattern2} -> {len(matches2)} matches")
    if matches2:
        return Path(matches2[-1])
    return None


def load_model_from_checkpoint(ckpt_path: Path, device: str) -> SocialJEPA:
    """Load a model from a checkpoint, inferring d_s from the state dict.

    Supports both SocialJEPA trainer checkpoints (state["model"]) and
    ablation baseline checkpoints (raw state_dict from FinetunedRepModel
    or ReconWMModel). All models have compatible encoder + predictor
    interfaces for multi-step evaluation.
    """
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(raw, dict) and "model" in raw:
        model_state = raw["model"]
    else:
        model_state = raw

    proj_weight = model_state["encoder.projection.weight"]
    d_s = proj_weight.shape[0]

    model = SocialJEPA(backbone_name="roberta-base", d_s=d_s)
    model.load_state_dict(model_state, strict=False)
    model = model.to(device)
    model.eval()
    logger.info(f"Loaded model (d_s={d_s}) from {ckpt_path}")
    return model


def run_multistep_eval(
    model: SocialJEPA,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    K: int = 5,
    probe_alpha: float | None = None,
) -> dict:
    """Run full multi-step evaluation: probe training + rollout decoding.

    Probes are fit on train_loader and scored on val_loader, which may hold any
    split. probe_alpha fixes the alpha of the per-domain breakdown; without it,
    the alpha with the best encoding R² on val_loader is used.
    """
    dev = torch.device(device)

    train_embs, train_Zs = [], []
    with torch.no_grad():
        for batch in train_loader:
            ids = batch["input_ids"].to(dev)
            mask = batch["attention_mask"].to(dev)
            s = model.encoder(ids[:, 0], mask[:, 0], corrupt=False)
            train_embs.append(s.cpu().numpy())
            train_Zs.append(batch["oracle_Z"][:, 0].numpy())
    train_emb = np.concatenate(train_embs)
    train_Z = np.concatenate(train_Zs)

    val_emb_k0, val_oracle_k0 = [], []
    val_domains = []
    preds_by_k = {k: [] for k in range(1, K + 1)}
    oracle_by_k = {k: [] for k in range(1, K + 1)}
    # Embedding-space metrics (independent of probe)
    cosine_by_k = {k: [] for k in range(1, K + 1)}
    mse_emb_by_k = {k: [] for k in range(1, K + 1)}

    with torch.no_grad():
        for batch in val_loader:
            ids = batch["input_ids"].to(dev)
            mask = batch["attention_mask"].to(dev)
            actions = batch["actions"].to(dev)
            tg = batch["time_gaps"].to(dev)
            oZ = batch["oracle_Z"]

            s0 = model.encoder(ids[:, 0], mask[:, 0], corrupt=False)
            predictions = model.predictor.rollout(s0, actions, tg)
            val_emb_k0.append(s0.cpu().numpy())
            val_oracle_k0.append(oZ[:, 0].numpy())
            if "domain" in batch:
                val_domains.append(batch["domain"].numpy())

            # Online-encoder embeddings of each step-k history (not the EMA target),
            # for embedding-space comparison
            for k_idx in range(K):
                k = k_idx + 1
                preds_by_k[k].append(predictions[:, k_idx].cpu().numpy())
                oracle_by_k[k].append(oZ[:, k].numpy())

                s_k_actual = model.encoder(ids[:, k], mask[:, k], corrupt=False)
                pred_k = predictions[:, k_idx]

                cos = torch.nn.functional.cosine_similarity(pred_k, s_k_actual, dim=-1)
                cosine_by_k[k].append(cos.cpu().numpy())
                mse = (pred_k - s_k_actual).pow(2).mean(dim=-1)
                mse_emb_by_k[k].append(mse.cpu().numpy())

    val_emb = np.concatenate(val_emb_k0)
    val_Z_k0 = np.concatenate(val_oracle_k0)
    val_dom = np.concatenate(val_domains) if val_domains else None
    preds_np = {k: np.concatenate(v) for k, v in preds_by_k.items()}
    oracle_np = {k: np.concatenate(v) for k, v in oracle_by_k.items()}

    results = {"encoding_r2": {}, "multistep_r2": {}, "embedding_space": {}}

    for alpha in RIDGE_ALPHAS:
        probe = Ridge(alpha=alpha)
        probe.fit(train_emb, train_Z)

        decoded_k0 = probe.predict(val_emb)
        enc_r2 = {}
        for j in range(NUM_DYNAMIC):
            enc_r2[DYNAMIC_NAMES[j]] = float(
                r2_score(val_Z_k0[:, NUM_TRAITS + j], decoded_k0[:, NUM_TRAITS + j])
            )
        enc_r2["mean"] = float(np.mean([v for v in enc_r2.values()]))
        results["encoding_r2"][f"alpha_{alpha}"] = enc_r2

        ms_r2 = {}
        for k in range(1, K + 1):
            decoded_k = probe.predict(preds_np[k])
            oracle_Zk = oracle_np[k]
            r2_k = {}
            for j in range(NUM_DYNAMIC):
                r2_k[DYNAMIC_NAMES[j]] = float(
                    r2_score(oracle_Zk[:, NUM_TRAITS + j], decoded_k[:, NUM_TRAITS + j])
                )
            r2_k["mean"] = float(np.mean([v for k2, v in r2_k.items()]))
            ms_r2[f"k={k}"] = r2_k
        results["multistep_r2"][f"alpha_{alpha}"] = ms_r2

    for k in range(1, K + 1):
        cos_vals = np.concatenate(cosine_by_k[k])
        mse_vals = np.concatenate(mse_emb_by_k[k])
        results["embedding_space"][f"k={k}"] = {
            "cosine_sim_mean": float(np.mean(cos_vals)),
            "cosine_sim_std": float(np.std(cos_vals)),
            "mse_mean": float(np.mean(mse_vals)),
        }

    if val_dom is not None:
        unique_domains = sorted(set(val_dom.tolist()))
        results["per_domain"] = {}
        if probe_alpha is not None:
            best_alpha = probe_alpha
            best_alpha_key = f"alpha_{probe_alpha}"
        else:
            best_alpha_key = max(results["encoding_r2"],
                                 key=lambda a: results["encoding_r2"][a]["mean"])
            best_alpha = float(best_alpha_key.split("_")[1])
        probe = Ridge(alpha=best_alpha)
        probe.fit(train_emb, train_Z)

        for dom_id in unique_domains:
            dom_name = DOMAIN_NAMES[dom_id] if dom_id < len(DOMAIN_NAMES) else f"domain_{dom_id}"
            dom_mask = val_dom == dom_id
            n_dom = int(dom_mask.sum())
            if n_dom < 5:
                continue

            enc_r2_dom = {}
            decoded_k0 = probe.predict(val_emb[dom_mask])
            for j in range(NUM_DYNAMIC):
                enc_r2_dom[DYNAMIC_NAMES[j]] = float(
                    r2_score(val_Z_k0[dom_mask, NUM_TRAITS + j], decoded_k0[:, NUM_TRAITS + j])
                )
            enc_r2_dom["mean"] = float(np.mean([v for v in enc_r2_dom.values()]))

            ms_r2_dom = {}
            for k in range(1, K + 1):
                decoded_k = probe.predict(preds_np[k][dom_mask])
                oracle_Zk = oracle_np[k][dom_mask]
                r2_k = {}
                for j in range(NUM_DYNAMIC):
                    r2_k[DYNAMIC_NAMES[j]] = float(
                        r2_score(oracle_Zk[:, NUM_TRAITS + j], decoded_k[:, NUM_TRAITS + j])
                    )
                r2_k["mean"] = float(np.mean([v for v in r2_k.values()]))
                ms_r2_dom[f"k={k}"] = r2_k

            results["per_domain"][dom_name] = {
                "n_windows": n_dom,
                "encoding_r2": {best_alpha_key: enc_r2_dom},
                "multistep_r2": {best_alpha_key: ms_r2_dom},
            }

    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-step prediction evaluation")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint-tag", default="best_encoding_r2",
                        help="Checkpoint tag to load (e.g. best_encoding_r2, epoch_010)")
    parser.add_argument("--configs", nargs="+",
                        default=["ds64_frozenenc"],
                        help="Config names whose checkpoints to evaluate, i.e. the "
                             "checkpoints/<config> folders of a run (default: "
                             "ds64_frozenenc, the paper's Social-JEPA config)")
    parser.add_argument("--ood-splits", nargs="*", default=None,
                        help="OOD splits to evaluate (e.g. ood_paired_threshold). "
                             "Uses frozen ID-trained probe. Pass without args for all 5.")
    parser.add_argument("--checkpoint-paths", nargs="+", default=None,
                        help="Direct checkpoint paths, one per config in --configs order. "
                             "Bypasses find_checkpoint when provided.")
    parser.add_argument("--probe-alpha", type=float, default=None,
                        help="Force a specific Ridge alpha for summary and per-domain "
                             "(e.g. 100.0). Default: the alpha with the best encoding R² "
                             "on the evaluated split.")
    parser.add_argument("--eval-split", default="id_val",
                        help="Split to evaluate on (id_val or id_test). "
                             "Probe is always trained on id_train.")
    parser.add_argument("--run-dir", default=None,
                        help="Specific run directory to load checkpoints from. "
                             "Avoids glob ambiguity when multiple seed runs exist.")
    parser.add_argument("--per-alpha-checkpoints", action="store_true",
                        help="Evaluate each probe alpha with its own checkpoint: "
                             "best_r2_alpha_<alpha>, else best_k1_alpha_<alpha>, else "
                             "best_encoding_r2. Ignores --checkpoint-tag.")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    if args.checkpoint_paths and len(args.checkpoint_paths) != len(args.configs):
        parser.error(f"--checkpoint-paths ({len(args.checkpoint_paths)}) must match --configs ({len(args.configs)})")
    if args.per_alpha_checkpoints and args.checkpoint_paths:
        parser.error("--per-alpha-checkpoints and --checkpoint-paths are mutually exclusive")

    run_dir = Path(args.run_dir) if args.run_dir else None

    OOD_ALL = [
        "ood_paired_threshold", "ood_paired_delay", "ood_paired_noise",
        "ood_paired_rare", "ood_paired_family",
    ]
    if args.ood_splits is not None and len(args.ood_splits) == 0:
        args.ood_splits = OOD_ALL

    data_dir = Path(args.data_dir)
    parquet_path = data_dir / "lid1k_observed.parquet"
    if not parquet_path.exists():
        logger.error(f"Parquet not found: {parquet_path}")
        sys.exit(1)

    logger.info("Loading tokenizer and datasets...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    train_ds = LIDDataset.from_parquet(
        parquet_path, tokenizer, K=args.K,
        split_filter="id_train", include_oracle=True,
    )
    eval_split = args.eval_split
    val_ds = LIDDataset.from_parquet(
        parquet_path, tokenizer, K=args.K,
        split_filter=eval_split, include_oracle=True,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lid_collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lid_collate_fn, num_workers=0,
    )
    logger.info(f"Train: {len(train_ds)} windows, Eval ({eval_split}): {len(val_ds)} windows")

    all_results = {}

    if args.per_alpha_checkpoints:
        for config_name in args.configs:
            combined = {"encoding_r2": {}, "multistep_r2": {}, "embedding_space": {}}
            emb_space_source = None

            for alpha in RIDGE_ALPHAS:
                alpha_tag = f"best_r2_alpha_{alpha}"
                ckpt = find_checkpoint(data_dir, config_name, alpha_tag, run_dir=run_dir)
                if ckpt is None:
                    # Try ablation naming convention (best_k1_alpha_X)
                    ckpt = find_checkpoint(data_dir, config_name, f"best_k1_alpha_{alpha}", run_dir=run_dir)
                if ckpt is None:
                    ckpt = find_checkpoint(data_dir, config_name, "best_encoding_r2", run_dir=run_dir)
                if ckpt is None:
                    logger.warning(f"No checkpoint for {config_name} alpha={alpha}, skipping")
                    continue

                logger.info(f"\n  {config_name} / alpha={alpha}: loading {ckpt.name}")
                model = load_model_from_checkpoint(ckpt, args.device)
                result = run_multistep_eval(
                    model, train_loader, val_loader, args.device, args.K,
                    probe_alpha=alpha,
                )

                akey = f"alpha_{alpha}"
                combined["encoding_r2"][akey] = result["encoding_r2"][akey]
                combined["multistep_r2"][akey] = result["multistep_r2"][akey]

                # Use alpha=100 checkpoint for embedding-space metrics (default operating point)
                if alpha == 100.0 or emb_space_source is None:
                    combined["embedding_space"] = result["embedding_space"]
                    emb_space_source = alpha

                if "per_domain" in result:
                    combined.setdefault("per_domain", {})
                    for dom, dom_r in result["per_domain"].items():
                        combined["per_domain"].setdefault(dom, {
                            "n_windows": dom_r["n_windows"],
                            "encoding_r2": {},
                            "multistep_r2": {},
                        })
                        # Per-domain results are alpha-keyed; merge them
                        combined["per_domain"][dom]["encoding_r2"].update(
                            dom_r.get("encoding_r2", {}))
                        combined["per_domain"][dom]["multistep_r2"].update(
                            dom_r.get("multistep_r2", {}))

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if combined["encoding_r2"]:
                all_results[config_name] = combined
            else:
                logger.warning(f"No per-alpha checkpoints found for {config_name}")
    else:
        # Standard mode: single checkpoint for all alphas
        ckpt_map = {}
        if args.checkpoint_paths:
            for cfg, p in zip(args.configs, args.checkpoint_paths):
                ckpt_map[cfg] = Path(p)
        for config_name in args.configs:
            if config_name in ckpt_map:
                ckpt = ckpt_map[config_name]
                if not ckpt.exists():
                    logger.warning(f"Checkpoint path does not exist: {ckpt}, skipping {config_name}")
                    continue
            else:
                ckpt = find_checkpoint(data_dir, config_name, args.checkpoint_tag, run_dir=run_dir)
                if ckpt is None:
                    logger.warning(f"No checkpoint found for {config_name}, skipping")
                    continue

            logger.info(f"\n{'='*60}")
            logger.info(f"Evaluating: {config_name} ({ckpt.name})")
            logger.info(f"{'='*60}")

            model = load_model_from_checkpoint(ckpt, args.device)
            result = run_multistep_eval(model, train_loader, val_loader, args.device, args.K,
                                        probe_alpha=args.probe_alpha)
            all_results[config_name] = result

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _alpha_key(result):
        if args.probe_alpha is not None:
            return f"alpha_{args.probe_alpha}"
        return max(result["encoding_r2"],
                   key=lambda a: result["encoding_r2"][a]["mean"])

    # OOD evaluation: probes are fit on id_train only
    ood_results = {}
    if args.ood_splits:
        logger.info(f"\n{'='*60}")
        logger.info(f"OOD EVALUATION ({len(args.ood_splits)} splits)")
        logger.info(f"{'='*60}")

        # Pre-load OOD dataloaders (reused across alphas in per-alpha mode)
        ood_loaders = {}
        for split_name in args.ood_splits:
            ood_ds = LIDDataset.from_parquet(
                parquet_path, tokenizer, K=args.K,
                split_filter=split_name, include_oracle=True,
            )
            if len(ood_ds) == 0:
                logger.warning(f"  {split_name}: 0 windows, skipping")
                continue
            ood_loaders[split_name] = DataLoader(
                ood_ds, batch_size=args.batch_size, shuffle=False,
                collate_fn=lid_collate_fn, num_workers=0,
            )
            logger.info(f"  {split_name}: {len(ood_ds)} windows")

        if args.per_alpha_checkpoints:
            # Per-alpha OOD: load each alpha's checkpoint, evaluate all OOD splits,
            # then move to the next alpha. Each checkpoint is loaded once;
            # run_multistep_eval still re-encodes the train set for every split.
            for config_name in args.configs:
                ood_combined = {}
                for split_name in ood_loaders:
                    ood_combined[split_name] = {
                        "encoding_r2": {}, "multistep_r2": {},
                        "embedding_space": {}, "per_domain": {},
                    }
                emb_space_sources = {}

                for alpha in RIDGE_ALPHAS:
                    alpha_tag = f"best_r2_alpha_{alpha}"
                    ckpt = find_checkpoint(data_dir, config_name, alpha_tag,
                                           run_dir=run_dir)
                    if ckpt is None:
                        # Try ablation naming convention (best_k1_alpha_X)
                        ckpt = find_checkpoint(data_dir, config_name,
                                               f"best_k1_alpha_{alpha}", run_dir=run_dir)
                    if ckpt is None:
                        ckpt = find_checkpoint(data_dir, config_name,
                                               "best_encoding_r2", run_dir=run_dir)
                    if ckpt is None:
                        continue

                    logger.info(f"\n  OOD alpha={alpha}: loading {ckpt.name}")
                    model = load_model_from_checkpoint(ckpt, args.device)

                    for split_name, ood_loader in ood_loaders.items():
                        logger.info(f"    {split_name}...")
                        result = run_multistep_eval(
                            model, train_loader, ood_loader, args.device, args.K,
                            probe_alpha=alpha,
                        )

                        akey = f"alpha_{alpha}"
                        combined = ood_combined[split_name]
                        combined["encoding_r2"][akey] = result["encoding_r2"][akey]
                        combined["multistep_r2"][akey] = result["multistep_r2"][akey]

                        if alpha == 100.0 or split_name not in emb_space_sources:
                            combined["embedding_space"] = result["embedding_space"]
                            emb_space_sources[split_name] = alpha

                        if "per_domain" in result:
                            for dom, dom_r in result["per_domain"].items():
                                combined["per_domain"].setdefault(dom, {
                                    "n_windows": dom_r["n_windows"],
                                    "encoding_r2": {},
                                    "multistep_r2": {},
                                })
                                combined["per_domain"][dom]["encoding_r2"].update(
                                    dom_r.get("encoding_r2", {}))
                                combined["per_domain"][dom]["multistep_r2"].update(
                                    dom_r.get("multistep_r2", {}))

                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                ood_results[config_name] = {
                    split_name: combined
                    for split_name, combined in ood_combined.items()
                    if combined["encoding_r2"]
                }
        else:
            # Standard OOD: single checkpoint for all alphas
            for config_name in args.configs:
                if args.checkpoint_paths:
                    idx = args.configs.index(config_name)
                    ckpt = Path(args.checkpoint_paths[idx])
                    if not ckpt.exists():
                        continue
                else:
                    ckpt = find_checkpoint(data_dir, config_name,
                                           args.checkpoint_tag, run_dir=run_dir)
                    if ckpt is None:
                        continue

                model = load_model_from_checkpoint(ckpt, args.device)
                ood_results[config_name] = {}

                for split_name, ood_loader in ood_loaders.items():
                    logger.info(f"  {config_name} / {split_name}")
                    result = run_multistep_eval(
                        model, train_loader, ood_loader, args.device, args.K,
                        probe_alpha=args.probe_alpha,
                    )
                    ood_results[config_name][split_name] = result

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("MULTI-STEP EVALUATION RESULTS (ID)")
    print("=" * 70)

    for config_name, result in all_results.items():
        print(f"\n  Config: {config_name}")

        for akey in sorted(result["encoding_r2"].keys(),
                           key=lambda a: float(a.split("_")[1])):
            enc = result["encoding_r2"][akey]
            print(f"\n    {akey}: encoding_R2={enc['mean']:.4f}")
            print(f"    {'k':>4s}  {'mean_R2':>8s}  ", end="")
            for dyn in DYNAMIC_NAMES:
                print(f"{dyn[:6]:>8s}  ", end="")
            print()
            print(f"    {'-'*(14 + 10*len(DYNAMIC_NAMES))}")
            ms = result["multistep_r2"][akey]
            for k in range(1, args.K + 1):
                kstr = f"k={k}"
                r2_k = ms[kstr]
                print(f"    {kstr:>4s}  {r2_k['mean']:>+8.4f}  ", end="")
                for dyn in DYNAMIC_NAMES:
                    print(f"{r2_k[dyn]:>+8.4f}  ", end="")
                print()

        es = result["embedding_space"]
        print("\n    Embedding space (probe-independent):")
        print(f"    {'k':>4s}  {'cosine':>8s}  {'MSE':>8s}")
        print(f"    {'-'*24}")
        for k in range(1, args.K + 1):
            kstr = f"k={k}"
            cos = es[kstr]["cosine_sim_mean"]
            mse = es[kstr]["mse_mean"]
            print(f"    {k:>4d}  {cos:>8.4f}  {mse:>8.4f}")

        # Per-domain tables are printed for one alpha only (_alpha_key)
        if "per_domain" in result:
            best_alpha = _alpha_key(result)
            print(f"\n    Per-domain breakdown (probe: {best_alpha}):")
            for dom_name, dom_r in result["per_domain"].items():
                # encoding_r2 is alpha-keyed (all alphas in per-alpha mode, one otherwise)
                enc_data = dom_r["encoding_r2"]
                if best_alpha in enc_data:
                    enc_mean = enc_data[best_alpha]["mean"]
                else:
                    first_key = next(iter(enc_data), None)
                    enc_mean = enc_data[first_key]["mean"] if first_key else 0.0
                print(f"\n      {dom_name} (n={dom_r['n_windows']}, enc R²={enc_mean:+.4f}):")
                print(f"      {'k':>4s}  {'mean_R2':>8s}  ", end="")
                for dyn in DYNAMIC_NAMES:
                    print(f"{dyn[:6]:>8s}  ", end="")
                print()
                print(f"      {'-'*(14 + 10*len(DYNAMIC_NAMES))}")
                # multistep_r2 may be alpha-keyed
                ms_data = dom_r["multistep_r2"]
                if best_alpha in ms_data:
                    ms_data = ms_data[best_alpha]
                for k in range(1, args.K + 1):
                    kstr = f"k={k}"
                    if kstr not in ms_data:
                        continue
                    r2_k = ms_data[kstr]
                    print(f"      {k:>4d}  {r2_k['mean']:>+8.4f}  ", end="")
                    for dyn in DYNAMIC_NAMES:
                        print(f"{r2_k[dyn]:>+8.4f}  ", end="")
                    print()

    if ood_results:
        print("\n" + "=" * 70)
        print("OOD EVALUATION RESULTS (frozen ID probe)")
        print("=" * 70)
        for config_name, splits in ood_results.items():
            print(f"\n  Config: {config_name}")
            for split_name, result in splits.items():
                best_alpha = _alpha_key(result)
                enc_r2 = result["encoding_r2"][best_alpha]["mean"]
                print(f"\n    {split_name} (encoding R²={enc_r2:+.4f}):")
                print(f"    {'k':>4s}  {'mean R²':>8s}  {'cosine':>8s}  {'MSE':>8s}")
                print(f"    {'-'*36}")
                ms = result["multistep_r2"][best_alpha]
                es = result["embedding_space"]
                for k in range(1, args.K + 1):
                    kstr = f"k={k}"
                    r2 = ms[kstr]["mean"]
                    cos = es[kstr]["cosine_sim_mean"]
                    mse = es[kstr]["mse_mean"]
                    print(f"    {k:>4d}  {r2:>+8.4f}  {cos:>8.4f}  {mse:>8.4f}")

    # With --checkpoint-paths, also save next to each checkpoint
    save_data = {"id": all_results}
    if ood_results:
        save_data["ood"] = ood_results

    saved_paths = []
    if args.checkpoint_paths:
        for ckpt_path in args.checkpoint_paths:
            run_dir = Path(ckpt_path).parent
            if run_dir.exists():
                per_run_path = run_dir / "multistep_eval.json"
                with open(per_run_path, "w") as f:
                    json.dump(save_data, f, indent=2, default=str)
                saved_paths.append(per_run_path)

    # Always save the combined file (overwritten by every run).
    combined_path = data_dir / "multistep_eval_results.json"
    with open(combined_path, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    saved_paths.append(combined_path)

    # Timestamped canonical copy (never overwritten)
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_parts = list(args.configs)
    if args.ood_splits:
        tag_parts.append("ood")
    tag = "_".join(tag_parts)
    ts_dir = data_dir / "runs" / f"{ts}_eval_{tag}"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_path = ts_dir / "multistep_eval.json"
    with open(ts_path, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    saved_paths.append(ts_path)

    for p in saved_paths:
        logger.info(f"Saved to {p}")
    print("=" * 70)


if __name__ == "__main__":
    main()
