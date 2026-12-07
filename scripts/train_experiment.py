#!/usr/bin/env python
r"""Train Social-JEPA configs (d_s, encoder learning rate, VICReg) and select
checkpoints by probe R² on id_val.

Every N epochs (--eval-every, default 2) and at the last epoch, the script
fits Ridge probes at each alpha in RIDGE_ALPHAS and saves two kinds of
checkpoint under <run>/checkpoints/<config>/:
  - social_jepa_best_r2_alpha_<alpha>.pt: model weights (no optimizer or EMA state),
    at the best k=1 R² for that alpha, so that multi-step evaluation can load one
    checkpoint per alpha;
  - social_jepa_best_encoding_r2.pt: full trainer state, at the best encoding R²
    over all alphas.

Results are saved to <data-dir>/runs/<timestamp>_seed<N>/.

Usage:
    # The paper's Social-JEPA run (one seed):
    python scripts/train_experiment.py --data-dir data/lid1k_v1 --configs ds64_frozenenc \
        --seed 42

    # Several seeds in sequence, each in its own run directory:
    python scripts/train_experiment.py --data-dir data/lid1k_v1 --configs ds64_frozenenc \
        --seeds 42 7 322 456 789

    # Short run on Apple silicon:
    python scripts/train_experiment.py --data-dir data/lid1k_v1 --configs ds64_frozenenc \
        --device mps --epochs 10
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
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
from social_jepa.evaluation import compute_collapse_diagnostics
from social_jepa.model import EMATargetEncoder, SocialJEPA
from social_jepa.trainer import SocialJEPATrainer, TrainConfig, _warmup_cosine_schedule
from social_jepa.utils import DYNAMIC_NAMES, NUM_DYNAMIC, NUM_TRAITS, resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_experiment")


# Training configs (choices for --configs). ds64_frozenenc is Social-JEPA.
CONFIGS = {
    "ds64_frozenenc": dict(d_s=64, lr=1e-4, lambda_cov=0.04, encoder_lr_factor=0.0),
    # d_s ablation
    "ds32_frozenenc": dict(d_s=32, lr=1e-4, lambda_cov=0.04, encoder_lr_factor=0.0),
    "ds128_frozenenc": dict(d_s=128, lr=1e-4, lambda_cov=0.04, encoder_lr_factor=0.0),
    "ds256_frozenenc": dict(d_s=256, lr=1e-4, lambda_cov=0.04, encoder_lr_factor=0.0),
    # VICReg ablation: JEPA loss only, no variance or covariance regularization
    "ds64_novicreg_frozenenc": dict(d_s=64, lr=1e-4, lambda_cov=0.0, lambda_var=0.0, encoder_lr_factor=0.0),
    # Encoder trained at 1% of the base learning rate
    "ds64_vslowenc": dict(d_s=64, lr=1e-4, lambda_cov=0.04, encoder_lr_factor=0.01),
}

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_checkpoint(
    trainer: SocialJEPATrainer,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> dict:
    """Compute encoding R² (k=0) and k=1 multi-step R² on val set.

    Per-alpha checkpoints are selected by k=1 R² (not encoding R²), because
    encoding R² can improve while multi-step R² degrades due to predictor
    overfitting.

    Returns per-alpha results for both metrics plus collapse diagnostics.
    """
    train_emb, train_Z = trainer.encode_dataset(train_loader)
    train_emb_np = train_emb.numpy()
    train_Z_np = train_Z.numpy()

    val_emb, val_Z0, val_pred_k1, val_Z1 = trainer.encode_and_predict_k1(val_loader)
    val_emb_np = val_emb.numpy()
    val_Z0_np = val_Z0.numpy()
    val_pred_np = val_pred_k1.numpy()
    val_Z1_np = val_Z1.numpy()

    diag = compute_collapse_diagnostics(val_emb_np)

    alpha_results = {}
    k1_results = {}
    for alpha in RIDGE_ALPHAS:
        probe = Ridge(alpha=alpha)
        probe.fit(train_emb_np, train_Z_np)

        decoded_k0 = probe.predict(val_emb_np)
        enc_r2 = {}
        for j in range(NUM_DYNAMIC):
            enc_r2[DYNAMIC_NAMES[j]] = float(
                r2_score(val_Z0_np[:, NUM_TRAITS + j], decoded_k0[:, NUM_TRAITS + j])
            )
        enc_r2["mean"] = float(np.mean(
            [v for k, v in enc_r2.items() if k != "mean"]
        ))
        alpha_results[f"alpha_{alpha}"] = enc_r2

        # k=1 multi-step R² (checkpoint selection metric)
        decoded_k1 = probe.predict(val_pred_np)
        ms_r2 = {}
        for j in range(NUM_DYNAMIC):
            ms_r2[DYNAMIC_NAMES[j]] = float(
                r2_score(val_Z1_np[:, NUM_TRAITS + j], decoded_k1[:, NUM_TRAITS + j])
            )
        ms_r2["mean"] = float(np.mean(
            [v for k, v in ms_r2.items() if k != "mean"]
        ))
        k1_results[f"alpha_{alpha}"] = ms_r2

    # Best alpha by encoding R² (for logging and the best_encoding_r2 checkpoint)
    best_enc_key = max(alpha_results, key=lambda k: alpha_results[k]["mean"])
    best_enc_r2 = alpha_results[best_enc_key]["mean"]

    # Best alpha by k=1 R² (logged only; per-alpha checkpoints use k1_results)
    best_k1_key = max(k1_results, key=lambda k: k1_results[k]["mean"])
    best_k1_r2 = k1_results[best_k1_key]["mean"]

    return {
        "alpha_results": alpha_results,
        "k1_results": k1_results,
        "best_alpha": best_enc_key,
        "best_mean_r2": best_enc_r2,
        "best_k1_alpha": best_k1_key,
        "best_k1_r2": best_k1_r2,
        "var_min": float(diag.per_dim_variance.min()),
        "var_mean": float(diag.per_dim_variance.mean()),
        "effective_rank": float(diag.effective_rank),
        "d_s": train_emb_np.shape[1],
    }


def run_single_config(
    config_name: str,
    config_overrides: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    args,
    run_dir: Path,
) -> dict:
    """Train one config for up to args.epochs, evaluating on val_loader every
    args.eval_every epochs to save checkpoints and apply --r2-patience."""

    d_s = config_overrides["d_s"]
    lr = config_overrides["lr"]
    lambda_cov = config_overrides["lambda_cov"]
    lambda_var = config_overrides.get("lambda_var", 1.0)
    encoder_lr_factor = config_overrides["encoder_lr_factor"]

    logger.info(f"\n{'='*70}")
    logger.info(f"CONFIG: {config_name} (d_s={d_s}, lr={lr}, λ_cov={lambda_cov}, "
                f"enc_lr_factor={encoder_lr_factor})")
    logger.info(f"{'='*70}")

    ckpt_dir = run_dir / "checkpoints" / config_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        K=args.K,
        warmup_steps=50,
        checkpoint_dir=str(ckpt_dir),
        log_every=10,
        lr=lr,
        lambda_cov=lambda_cov,
        lambda_var=lambda_var,
        encoder_lr_factor=encoder_lr_factor,
    )

    model = SocialJEPA(backbone_name="roberta-base", d_s=d_s)
    trainer = SocialJEPATrainer(model, cfg, device=args.device)

    # Set up EMA and scheduler manually for per-epoch control
    total_steps = len(train_loader) * cfg.max_epochs // cfg.grad_accum_steps

    trainer.ema = EMATargetEncoder(
        model.encoder,
        tau_base=cfg.tau_base,
        tau_final=cfg.tau_final,
        total_steps=total_steps,
    ).to(trainer.device)

    from torch.optim.lr_scheduler import LambdaLR
    trainer.scheduler = LambdaLR(
        trainer.optimizer,
        lr_lambda=_warmup_cosine_schedule(cfg.warmup_steps, total_steps),
    )

    results = {
        "config_name": config_name,
        "config": config_overrides,
        "train_config": asdict(cfg),
        "epochs": [],
        "best_encoding_r2": -999.0,
        "best_epoch": -1,
        "best_alpha": None,
        # Per-alpha best tracking: selected by k=1 multi-step R²
        "best_per_alpha": {
            f"alpha_{a}": {"best_k1_r2": -999.0, "best_enc_r2": -999.0, "best_epoch": -1}
            for a in RIDGE_ALPHAS
        },
    }

    r2_patience_counter = 0
    r2_patience = args.r2_patience

    for epoch in range(cfg.max_epochs):
        t0 = time.time()
        train_metrics = trainer._train_epoch(train_loader)
        elapsed = time.time() - t0

        val_loss = trainer._validate(val_loader)

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "val_loss": val_loss,
            "jepa": train_metrics["jepa"],
            "var": train_metrics["var"],
            "cov": train_metrics["cov"],
            "tau": float(trainer.ema.tau),
            "elapsed_s": elapsed,
        }

        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            trainer.save_checkpoint(f"epoch_{epoch + 1:03d}")

        if (epoch + 1) % args.eval_every == 0 or (epoch + 1) == cfg.max_epochs:
            logger.info(f"  Evaluating at epoch {epoch + 1} (d_s={d_s})...")
            eval_result = evaluate_checkpoint(trainer, train_loader, val_loader)
            epoch_result["eval"] = eval_result

            logger.info(f"  Enc R² = {eval_result['best_mean_r2']:.4f} ({eval_result['best_alpha']}), "
                        f"k=1 R² = {eval_result['best_k1_r2']:.4f} ({eval_result['best_k1_alpha']}), "
                        f"eff_rank={eval_result['effective_rank']:.1f}/{d_s}")

            for akey in sorted(eval_result["alpha_results"].keys(),
                               key=lambda a: float(a.split("_")[1])):
                enc = eval_result["alpha_results"][akey]["mean"]
                k1 = eval_result["k1_results"][akey]["mean"]
                logger.info(f"    {akey}: enc={enc:.4f}  k1={k1:+.4f}")

            # Full checkpoint (optimizer, EMA and scheduler state included) at the
            # best encoding R² over all alphas
            best_r2 = eval_result["best_mean_r2"]
            if best_r2 > results["best_encoding_r2"]:
                results["best_encoding_r2"] = best_r2
                results["best_epoch"] = epoch + 1
                results["best_alpha"] = eval_result["best_alpha"]
                trainer.save_checkpoint("best_encoding_r2")

            # Per-alpha checkpoint saving: selected by k=1 R²
            any_alpha_improved = False
            for akey, k1_r2 in eval_result["k1_results"].items():
                mean_k1 = k1_r2["mean"]
                prev = results["best_per_alpha"][akey]
                if mean_k1 > prev["best_k1_r2"]:
                    prev["best_k1_r2"] = mean_k1
                    prev["best_enc_r2"] = eval_result["alpha_results"][akey]["mean"]
                    prev["best_epoch"] = epoch + 1
                    trainer.save_eval_checkpoint(f"best_r2_{akey}")
                    logger.info(f"    >> New best {akey} k1={mean_k1:+.4f} (enc={prev['best_enc_r2']:.4f})")
                    any_alpha_improved = True

            if any_alpha_improved:
                r2_patience_counter = 0
            else:
                r2_patience_counter += 1

        msg = (
            f"Epoch {epoch+1}/{cfg.max_epochs} "
            f"train={train_metrics['loss']:.4f} "
            f"(jepa={train_metrics['jepa']:.4f} var={train_metrics['var']:.4f} "
            f"cov={train_metrics['cov']:.4f}) "
            f"val={val_loss:.4f} tau={trainer.ema.tau:.6f} [{elapsed:.1f}s]"
        )
        if "eval" in epoch_result:
            msg += f" enc={eval_result['best_mean_r2']:.4f} k1={eval_result['best_k1_r2']:+.4f}"
        logger.info(msg)

        results["epochs"].append(epoch_result)

        # Early stop on k=1 multi-step R²
        if r2_patience > 0 and r2_patience_counter >= r2_patience:
            logger.info(f"  Early stopping: no alpha k=1 R² improved for "
                        f"{r2_patience} evals")
            results["early_stopped"] = True
            results["stopped_at_epoch"] = epoch + 1
            break
    else:
        results["early_stopped"] = False

    return results


def main():
    parser = argparse.ArgumentParser(description="Social-JEPA training experiment")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=2,
                        help="Evaluate on id_val every N epochs and at the last epoch. "
                             "Each evaluation selects checkpoints and counts toward "
                             "--r2-patience.")
    parser.add_argument("--configs", nargs="+", default=["ds64_frozenenc"],
                        choices=list(CONFIGS.keys()),
                        help="Configs to train in sequence (default: ds64_frozenenc, "
                             "the paper's Social-JEPA config)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (ignored if --seeds is set)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Run multiple seeds sequentially (e.g. --seeds 42 123 7)")
    parser.add_argument("--r2-patience", type=int, default=10,
                        help="Stop after N consecutive evaluations in which no alpha's "
                             "k=1 R² improved (0 disables)")
    parser.add_argument("--save-every", type=int, default=0,
                        help="Also save social_jepa_epoch_<NNN>.pt every N epochs (0: best "
                             "checkpoints only). Useful for training dynamics figures.")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    seeds = args.seeds if args.seeds else [args.seed]

    data_dir = Path(args.data_dir)
    parquet_path = data_dir / "lid1k_observed.parquet"
    if not parquet_path.exists():
        logger.error(f"Parquet file not found: {parquet_path}")
        sys.exit(1)

    # Load data once (shared across seeds)
    logger.info("Loading tokenizer and building datasets...")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    train_ds = LIDDataset.from_parquet(
        parquet_path, tokenizer, K=args.K,
        split_filter="id_train", include_oracle=True,
    )
    val_ds = LIDDataset.from_parquet(
        parquet_path, tokenizer, K=args.K,
        split_filter="id_val", include_oracle=True,
    )
    logger.info(f"Train windows: {len(train_ds)}, Val windows: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lid_collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lid_collate_fn, num_workers=0,
    )

    all_seed_results = {}

    for seed in seeds:
        set_seed(seed)
        logger.info(f"\n{'#'*70}")
        logger.info(f"# SEED {seed}")
        logger.info(f"{'#'*70}")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = data_dir / "runs" / f"{ts}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Run directory: {run_dir}")

        all_results = {
            "run_config": {
                "timestamp": ts,
                "seed": seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "eval_every": args.eval_every,
                "K": args.K,
                "device": args.device,
                "ridge_alphas": RIDGE_ALPHAS,
                "train_windows": len(train_ds),
                "val_windows": len(val_ds),
            },
            "configs": {},
        }

        for config_name in args.configs:
            set_seed(seed)
            config_overrides = CONFIGS[config_name]
            result = run_single_config(
                config_name, config_overrides,
                train_loader, val_loader, args, run_dir,
            )
            all_results["configs"][config_name] = result

        results_path = run_dir / "train_results.json"
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"Saved results to {results_path}")

        all_seed_results[f"seed_{seed}"] = {
            "run_dir": str(run_dir),
            "results": all_results,
        }

    combined_path = data_dir / "all_seeds_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_seed_results, f, indent=2, default=str)
    logger.info(f"\nSaved combined results to {combined_path}")

    print("\n" + "=" * 70)
    print("TRAINING RESULTS SUMMARY")
    print("=" * 70)

    for seed_key, seed_data in all_seed_results.items():
        seed_results = seed_data["results"]
        print(f"\n  {seed_key} (run: {Path(seed_data['run_dir']).name})")

        for config_name, result in seed_results["configs"].items():
            d_s = result["config"]["d_s"]
            print(f"\n    Config: {config_name} (d_s={d_s})")
            print(f"    Best enc R²: {result['best_encoding_r2']:.4f} "
                  f"(epoch {result['best_epoch']}, {result['best_alpha']})")
            print("    Per-alpha best k=1 R²:")
            for akey, info in result["best_per_alpha"].items():
                print(f"      {akey}: k1={info['best_k1_r2']:+.4f} "
                      f"enc={info['best_enc_r2']:.4f} (epoch {info['best_epoch']})")

            print(f"\n    {'Ep':>4s}  {'Train':>7s}  {'Val':>7s}  "
                  f"{'enc':>7s}  {'k1':>7s}  "
                  f"{'enc':>7s}  {'k1':>7s}  "
                  f"{'enc':>7s}  {'k1':>7s}  "
                  f"{'Rank':>6s}")
            print(f"    {'':>4s}  {'':>7s}  {'':>7s}  "
                  f"{'α=100':>7s}  {'α=100':>7s}  "
                  f"{'α=1k':>7s}  {'α=1k':>7s}  "
                  f"{'α=10k':>7s}  {'α=10k':>7s}  "
                  f"{'':>6s}")
            print(f"    {'-'*79}")
            for ep in result["epochs"]:
                ev = ep.get("eval")
                if ev is None:
                    continue
                a100_enc = ev["alpha_results"].get("alpha_100.0", {}).get("mean", float("nan"))
                a100_k1 = ev["k1_results"].get("alpha_100.0", {}).get("mean", float("nan"))
                a1k_enc = ev["alpha_results"].get("alpha_1000.0", {}).get("mean", float("nan"))
                a1k_k1 = ev["k1_results"].get("alpha_1000.0", {}).get("mean", float("nan"))
                a10k_enc = ev["alpha_results"].get("alpha_10000.0", {}).get("mean", float("nan"))
                a10k_k1 = ev["k1_results"].get("alpha_10000.0", {}).get("mean", float("nan"))
                print(
                    f"    {ep['epoch']:>4d}  {ep['train_loss']:>7.4f}  {ep['val_loss']:>7.4f}  "
                    f"{a100_enc:>7.4f}  {a100_k1:>+7.4f}  "
                    f"{a1k_enc:>7.4f}  {a1k_k1:>+7.4f}  "
                    f"{a10k_enc:>7.4f}  {a10k_k1:>+7.4f}  "
                    f"{ev['effective_rank']:>6.1f}"
                )

    print("\n" + "=" * 70)
    best_r2 = -999
    best_info = ""
    for seed_key, seed_data in all_seed_results.items():
        for cfg_name, r in seed_data["results"]["configs"].items():
            if r["best_encoding_r2"] > best_r2:
                best_r2 = r["best_encoding_r2"]
                best_info = f"{seed_key}/{cfg_name}"
    print(f"Best overall: R²={best_r2:.4f} [{best_info}]")
    print("=" * 70)


if __name__ == "__main__":
    main()
