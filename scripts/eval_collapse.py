#!/usr/bin/env python
r"""Collapse diagnostics for Social-JEPA and ablation baselines.

Compares representational collapse across model variants:
  - Social-JEPA (EMA + multi-step + VICReg)
  - Finetuned-Rep, --finetuned-rep-checkpoint (self-targets, no EMA, single-step)
  - ReconWM, --reconwm-checkpoint (reconstruction, no EMA)
  - Random encoder (pretrained RoBERTa-base + untrained random projection)

For each model, computes:
  - Per-dimension variance of encoder embeddings
  - Singular value spectrum
  - Effective rank (exp of entropy of normalized singular values)
  - Off-diagonal covariance energy

For models with a predictor, the same diagnostics are computed on predicted
embeddings at rollout horizons k=1..K.

Usage:
    # Full comparison:
    python scripts/eval_collapse.py --data-dir data/lid1k_v1 --device cuda \
        --jepa-checkpoint path/to/social_jepa_best_encoding_r2.pt \
        --finetuned-rep-checkpoint path/to/finetuned_rep_frozen/best_encoding_r2.pt \
        --reconwm-checkpoint path/to/recon_wm_frozen/best_encoding_r2.pt

    # JEPA only:
    python scripts/eval_collapse.py --data-dir data/lid1k_v1 --device cuda \
        --jepa-checkpoint path/to/social_jepa_best_encoding_r2.pt

    # Random encoder only (no checkpoint needed):
    python scripts/eval_collapse.py --data-dir data/lid1k_v1 --device cpu
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.dataset import LIDDataset, lid_collate_fn
from social_jepa.evaluation import CollapseDiagnostics, compute_collapse_diagnostics
from social_jepa.model import (
    FinetunedRepModel,
    ReconWMModel,
    SocialJEPA,
    SocialJEPAEncoder,
)
from social_jepa.utils import resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_collapse")


def _infer_d_s(state_dict: dict) -> int:
    """Infer d_s from encoder projection weight shape."""
    key = "encoder.projection.weight"
    if key not in state_dict:
        raise KeyError(f"Cannot infer d_s: '{key}' not in state_dict")
    return state_dict[key].shape[0]


def load_jepa(ckpt_path: Path, device: str) -> Tuple[SocialJEPA, int]:
    """Load Social-JEPA model. Returns (model, d_s)."""
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    d_s = _infer_d_s(state)
    model = SocialJEPA(backbone_name="roberta-base", d_s=d_s)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    logger.info(f"Loaded JEPA (d_s={d_s}) from {ckpt_path}")
    return model, d_s


def load_finetuned_rep(ckpt_path: Path, device: str) -> Tuple[FinetunedRepModel, int]:
    """Load a Finetuned-Rep checkpoint (a raw state_dict or {"model": state_dict})."""
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    d_s = _infer_d_s(state)
    model = FinetunedRepModel(backbone_name="roberta-base", d_s=d_s)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    logger.info(f"Loaded Finetuned-Rep (d_s={d_s}) from {ckpt_path}")
    return model, d_s


def load_reconwm(ckpt_path: Path, device: str) -> Tuple[ReconWMModel, int]:
    """Load a ReconWM checkpoint (a raw state_dict or {"model": state_dict})."""
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    d_s = _infer_d_s(state)
    model = ReconWMModel(backbone_name="roberta-base", d_s=d_s)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    logger.info(f"Loaded ReconWM (d_s={d_s}) from {ckpt_path}")
    return model, d_s


def make_random_encoder(d_s: int, device: str) -> SocialJEPAEncoder:
    """Create a pretrained RoBERTa-base encoder with an untrained random projection."""
    encoder = SocialJEPAEncoder(backbone_name="roberta-base", d_s=d_s)
    encoder.to(device).eval()
    logger.info(f"Created random encoder (d_s={d_s})")
    return encoder


def extract_embeddings(
    encoder_fn: Callable,
    loader: DataLoader,
    device: str,
) -> np.ndarray:
    """Extract encoder embeddings for all samples in loader.

    encoder_fn: callable(input_ids, attention_mask) -> (B, d_s)
    """
    all_emb = []
    dev = torch.device(device)
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(dev)[:, 0]      # (B, L) step 0
            mask = batch["attention_mask"].to(dev)[:, 0]
            emb = encoder_fn(ids, mask)
            all_emb.append(emb.cpu().numpy())
    return np.concatenate(all_emb, axis=0)


def extract_predictor_embeddings(
    encoder_fn: Callable,
    predictor: torch.nn.Module,
    loader: DataLoader,
    device: str,
    K: int,
) -> Dict[int, np.ndarray]:
    """Extract predictor rollout embeddings at each horizon k=1..K."""
    dev = torch.device(device)
    preds_by_k: Dict[int, list] = {k: [] for k in range(1, K + 1)}

    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(dev)
            mask = batch["attention_mask"].to(dev)
            actions = batch["actions"].to(dev)[:, :K]
            time_gaps = batch["time_gaps"].to(dev)[:, :K]

            s0 = encoder_fn(ids[:, 0], mask[:, 0])
            predictions = predictor.rollout(s0, actions, time_gaps)  # (B, K, d_s)

            for k_idx in range(K):
                preds_by_k[k_idx + 1].append(predictions[:, k_idx].cpu().numpy())

    return {k: np.concatenate(v, axis=0) for k, v in preds_by_k.items()}


def diag_to_dict(diag: CollapseDiagnostics) -> dict:
    """Convert CollapseDiagnostics to JSON-serializable dict."""
    return {
        "effective_rank": diag.effective_rank,
        "off_diag_cov_energy": diag.off_diag_cov_energy,
        "var_min": float(diag.per_dim_variance.min()),
        "var_mean": float(diag.per_dim_variance.mean()),
        "var_max": float(diag.per_dim_variance.max()),
        "var_std": float(diag.per_dim_variance.std()),
        "per_dim_variance": diag.per_dim_variance.tolist(),
        "singular_values_top10": diag.singular_values[:10].tolist(),
        "singular_values_ratio_1_to_last": (
            float(diag.singular_values[0] / max(diag.singular_values[-1], 1e-12))
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Collapse diagnostics")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--jepa-checkpoint", default="",
                        help="Social-JEPA checkpoint path")
    parser.add_argument("--finetuned-rep-checkpoint", default="",
                        help="Finetuned-Rep checkpoint path")
    parser.add_argument("--reconwm-checkpoint", default="",
                        help="ReconWM checkpoint path")
    parser.add_argument("--split", default="id_test",
                        help="Data split for evaluation")
    parser.add_argument("--K", type=int, default=5,
                        help="Rollout horizon for predictor diagnostics")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-s", type=int, default=64,
                        help="d_s for random encoder (overridden if checkpoint provided)")
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    data_dir = Path(args.data_dir)
    dev = args.device

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    dataset = LIDDataset.from_parquet(
        data_dir / "lid1k_observed.parquet", tokenizer, K=args.K,
        split_filter=args.split, include_oracle=True,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=lid_collate_fn, num_workers=0,
    )
    logger.info(f"Loaded {len(dataset)} windows from {args.split}")

    models: Dict[str, dict] = {}  # name -> {"encoder_fn", "predictor", "d_s"}
    d_s_ref = args.d_s

    if args.jepa_checkpoint:
        model, d_s = load_jepa(Path(args.jepa_checkpoint), dev)
        d_s_ref = d_s
        models["Social-JEPA"] = {
            "encoder_fn": lambda ids, mask, m=model: m.encoder(ids, mask, corrupt=False),
            "predictor": model.predictor,
            "d_s": d_s,
        }

    if args.finetuned_rep_checkpoint:
        finetuned_rep_model, d_s = load_finetuned_rep(Path(args.finetuned_rep_checkpoint), dev)
        d_s_ref = d_s
        models["Finetuned-Rep"] = {
            "encoder_fn": lambda ids, mask, m=finetuned_rep_model: m.encoder(ids, mask, corrupt=False),
            "predictor": finetuned_rep_model.predictor,
            "d_s": d_s,
        }

    if args.reconwm_checkpoint:
        reconwm_model, d_s = load_reconwm(Path(args.reconwm_checkpoint), dev)
        d_s_ref = d_s
        models["ReconWM"] = {
            "encoder_fn": lambda ids, mask, m=reconwm_model: m.encoder(ids, mask, corrupt=False),
            "predictor": reconwm_model.predictor,
            "d_s": d_s,
        }

    random_enc = make_random_encoder(d_s_ref, dev)
    models["Random"] = {
        "encoder_fn": lambda ids, mask, e=random_enc: e(ids, mask, corrupt=False),
        "predictor": None,
        "d_s": d_s_ref,
    }

    encoder_diags: Dict[str, CollapseDiagnostics] = {}
    pred_diags: Dict[str, Dict[int, CollapseDiagnostics]] = {}
    results = {"models": {}}

    for name, info in models.items():
        logger.info(f"\n--- {name} (d_s={info['d_s']}) ---")

        logger.info("  Extracting encoder embeddings...")
        emb = extract_embeddings(info["encoder_fn"], loader, dev)
        logger.info(f"  Embeddings shape: {emb.shape}")

        diag = compute_collapse_diagnostics(emb)
        encoder_diags[name] = diag
        logger.info(f"  Effective rank: {diag.effective_rank:.1f}/{info['d_s']}")
        logger.info(f"  Variance: min={diag.per_dim_variance.min():.4f}, "
                     f"mean={diag.per_dim_variance.mean():.4f}")
        logger.info(f"  Off-diag cov energy: {diag.off_diag_cov_energy:.4f}")

        model_result = {
            "d_s": info["d_s"],
            "n_samples": emb.shape[0],
            "encoder": diag_to_dict(diag),
        }

        if info["predictor"] is not None:
            logger.info(f"  Extracting predictor embeddings (K={args.K})...")
            pred_emb = extract_predictor_embeddings(
                info["encoder_fn"], info["predictor"], loader, dev, args.K,
            )
            model_pred_diags = {}
            model_result["predictor"] = {}
            for k in sorted(pred_emb.keys()):
                k_diag = compute_collapse_diagnostics(pred_emb[k])
                model_pred_diags[k] = k_diag
                model_result["predictor"][f"k={k}"] = diag_to_dict(k_diag)
                logger.info(f"    k={k}: eff_rank={k_diag.effective_rank:.1f}, "
                            f"var_mean={k_diag.per_dim_variance.mean():.4f}")
            pred_diags[name] = model_pred_diags

        results["models"][name] = model_result

    results["metadata"] = {
        "split": args.split,
        "K": args.K,
        "device": dev,
        "checkpoints": {
            "jepa": args.jepa_checkpoint or None,
            "finetuned_rep": args.finetuned_rep_checkpoint or None,
            "reconwm": args.reconwm_checkpoint or None,
        },
    }

    tag = f"_{args.run_tag}" if args.run_tag else ""
    out_path = data_dir / f"collapse_diagnostics{tag}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSaved results to {out_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_dir = data_dir / "runs" / f"{ts}_collapse{tag}"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_path = ts_dir / f"collapse_diagnostics{tag}.json"
    with open(ts_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Timestamped copy: {ts_path}")

    print("\n" + "=" * 80)
    print("  COLLAPSE DIAGNOSTICS SUMMARY")
    print("=" * 80)
    print(f"  Split: {args.split}, K={args.K}, Samples: {len(dataset)} windows")
    print()

    header = (f"  {'Model':<22s}  {'d_s':>4s}  {'Eff.Rank':>9s}  "
              f"{'Var(min)':>9s}  {'Var(mean)':>9s}  {'OffDiag':>9s}  "
              f"{'SV1/SVn':>9s}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    for name in models:
        d = results["models"][name]
        enc = d["encoder"]
        print(f"  {name:<22s}  {d['d_s']:>4d}  {enc['effective_rank']:>9.1f}  "
              f"{enc['var_min']:>9.4f}  {enc['var_mean']:>9.4f}  "
              f"{enc['off_diag_cov_energy']:>9.4f}  "
              f"{enc['singular_values_ratio_1_to_last']:>9.1f}")

    if pred_diags:
        print()
        print("  Effective rank over rollout horizon:")
        k_header = f"  {'Model':<22s}  {'k=0':>7s}"
        for k in range(1, args.K + 1):
            k_header += f"  {'k=' + str(k):>7s}"
        print(k_header)
        print("  " + "-" * (len(k_header) - 2))

        for name, k_diags in pred_diags.items():
            row = f"  {name:<22s}  {encoder_diags[name].effective_rank:>7.1f}"
            for k in range(1, args.K + 1):
                if k in k_diags:
                    row += f"  {k_diags[k].effective_rank:>7.1f}"
                else:
                    row += f"  {'---':>7s}"
            print(row)

    print("=" * 80)


if __name__ == "__main__":
    main()
