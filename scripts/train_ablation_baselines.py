#!/usr/bin/env python
r"""Train ablation baselines: Finetuned-Rep and ReconWM.

These isolate specific components of Social-JEPA:
  - Finetuned-Rep: same encoder, single-step L2 + VICReg, no EMA, no multi-step
  - ReconWM: same encoder + predictor + VICReg, reconstruction decoder, no EMA

Shares Social-JEPA's evaluation protocol: the same Ridge alphas, per-alpha k=1 R²
checkpoint selection on ID-val, and r2-patience early stopping. Defaults: batch
size 32, 30 epochs, eval every 2 epochs, r2-patience 7 evals.

Checkpoints go to <data-dir>/runs/<timestamp>_ablation_seed<N>/checkpoints/<config>/
as raw state_dicts: best_k1_alpha_<alpha>.pt per alpha and best_encoding_r2.pt.

Usage (the paper's Finetuned-Rep and ReconWM configs; repeat for each seed):
    python scripts/train_ablation_baselines.py --data-dir data/lid1k_v1 \
        --configs finetuned_rep_frozen --seed 42
    python scripts/train_ablation_baselines.py --data-dir data/lid1k_v1 \
        --configs recon_wm_frozen --batch-size 8 --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.dataset import LIDDataset, lid_collate_fn
from social_jepa.evaluation import compute_collapse_diagnostics
from social_jepa.model import (
    FinetunedRepModel, FinetunedRepLoss,
    ReconWMModel, ReconWMLoss,
)
from social_jepa.utils import DYNAMIC_NAMES, NUM_DYNAMIC, NUM_TRAITS, resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ablation_baselines")


# Both configs freeze the RoBERTa backbone, as Social-JEPA does.
CONFIGS = {
    "finetuned_rep_frozen": dict(
        model_type="finetuned_rep", d_s=64, lr=1e-4, lambda_cov=0.04,
    ),
    "recon_wm_frozen": dict(
        model_type="recon_wm", d_s=64, lr=1e-4, lambda_cov=0.04,
        decoder_d_model=512, decoder_nhead=8, decoder_layers=4,
    ),
}

# Same Ridge alphas as train_experiment.py
RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def warmup_cosine_schedule(warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


def evaluate_checkpoint_r2(
    model, device, train_loader, val_loader,
) -> dict:
    """Compute encoding R² (k=0) and k=1 multi-step R² on val set.

    Per-alpha checkpoints are selected by k=1 R² rather than encoding R²:
    encoding R² can improve while multi-step R² degrades from predictor overfit.
    """
    model.eval()

    train_emb_list, train_Z_list = [], []
    for batch in train_loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        with torch.no_grad():
            s = model.encoder(ids[:, 0], mask[:, 0], corrupt=False)
        train_emb_list.append(s.cpu())
        if "oracle_Z" in batch:
            train_Z_list.append(batch["oracle_Z"][:, 0].cpu())
    train_emb = torch.cat(train_emb_list).numpy()
    train_Z = torch.cat(train_Z_list).numpy()

    val_emb_list, val_Z0_list = [], []
    val_pred_list, val_Z1_list = [], []
    for batch in val_loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        acts = batch["actions"].to(device)
        tg = batch["time_gaps"].to(device)
        with torch.no_grad():
            s0 = model.encoder(ids[:, 0], mask[:, 0], corrupt=False)
            s1_pred = model.predictor(s0, acts[:, 0], tg[:, 0])
        val_emb_list.append(s0.cpu())
        val_pred_list.append(s1_pred.cpu())
        val_Z0_list.append(batch["oracle_Z"][:, 0].cpu())
        val_Z1_list.append(batch["oracle_Z"][:, 1].cpu())

    val_emb = torch.cat(val_emb_list).numpy()
    val_Z0 = torch.cat(val_Z0_list).numpy()
    val_pred = torch.cat(val_pred_list).numpy()
    val_Z1 = torch.cat(val_Z1_list).numpy()

    diag = compute_collapse_diagnostics(val_emb)

    alpha_results = {}  # encoding R² (k=0)
    k1_results = {}     # multi-step R² (k=1)

    for alpha in RIDGE_ALPHAS:
        probe = Ridge(alpha=alpha)
        probe.fit(train_emb, train_Z)

        # Encoding R² (k=0): probe applied to encoder outputs
        decoded_k0 = probe.predict(val_emb)
        enc_r2 = {}
        for j in range(NUM_DYNAMIC):
            name = DYNAMIC_NAMES[j]
            enc_r2[name] = float(
                r2_score(val_Z0[:, NUM_TRAITS + j], decoded_k0[:, NUM_TRAITS + j])
            )
        enc_r2["mean"] = float(np.mean(
            [v for k, v in enc_r2.items() if k != "mean"]
        ))
        alpha_results[f"alpha_{alpha}"] = enc_r2

        # k=1 multi-step R²: probe applied to predictor outputs
        decoded_k1 = probe.predict(val_pred)
        ms_r2 = {}
        for j in range(NUM_DYNAMIC):
            name = DYNAMIC_NAMES[j]
            ms_r2[name] = float(
                r2_score(val_Z1[:, NUM_TRAITS + j], decoded_k1[:, NUM_TRAITS + j])
            )
        ms_r2["mean"] = float(np.mean(
            [v for k, v in ms_r2.items() if k != "mean"]
        ))
        k1_results[f"alpha_{alpha}"] = ms_r2

    best_enc_key = max(alpha_results, key=lambda k: alpha_results[k]["mean"])
    best_k1_key = max(k1_results, key=lambda k: k1_results[k]["mean"])

    return {
        "alpha_results": alpha_results,
        "k1_results": k1_results,
        "best_alpha": best_enc_key,
        "best_mean_r2": alpha_results[best_enc_key]["mean"],
        "best_k1_alpha": best_k1_key,
        "best_k1_r2": k1_results[best_k1_key]["mean"],
        "var_min": float(diag.per_dim_variance.min()),
        "var_mean": float(diag.per_dim_variance.mean()),
        "effective_rank": float(diag.effective_rank),
        "d_s": train_emb.shape[1],
    }


def train_finetuned_rep(
    config: dict, train_loader, val_loader, args, run_dir: Path,
    config_name: str,
) -> dict:
    d_s = config["d_s"]
    lr = config["lr"]
    lambda_cov = config["lambda_cov"]

    logger.info(f"\n{'='*70}")
    logger.info(f"Finetuned-Rep (d_s={d_s}, lr={lr}, λ_cov={lambda_cov})")
    logger.info(f"{'='*70}")

    ckpt_dir = run_dir / "checkpoints" / config_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = FinetunedRepModel(backbone_name="roberta-base", d_s=d_s)
    device = torch.device(args.device)
    model = model.to(device)

    criterion = FinetunedRepLoss(lambda_var=1.0, lambda_cov=lambda_cov)

    for p in model.encoder.backbone.parameters():
        p.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=lr, weight_decay=0.01)

    total_steps = len(train_loader) * args.epochs
    scheduler = LambdaLR(
        optimizer, lr_lambda=warmup_cosine_schedule(50, total_steps),
    )

    results = {
        "config_name": config_name,
        "config": config,
        "epochs": [],
        "best_encoding_r2": -999.0,
        "best_epoch": -1,
        # Per-alpha best tracking: selected by k=1 multi-step R²
        "best_per_alpha": {
            f"alpha_{a}": {"best_k1_r2": -999.0, "best_enc_r2": -999.0, "best_epoch": -1}
            for a in RIDGE_ALPHAS
        },
    }

    r2_patience_counter = 0
    r2_patience = args.r2_patience

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "l2": 0.0, "var": 0.0, "cov": 0.0}
        n_batches = 0

        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            acts = batch["actions"].to(device)
            tg = batch["time_gaps"].to(device)

            s0, prediction, target = model(ids, mask, acts, tg)
            loss_dict = criterion(prediction, target, s0)

            optimizer.zero_grad()
            loss_dict["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            for k in running:
                running[k] += loss_dict[k].item() if isinstance(loss_dict[k], torch.Tensor) else loss_dict[k]
            n_batches += 1

        elapsed = time.time() - t0
        avg = {k: v / max(n_batches, 1) for k, v in running.items()}

        epoch_result = {"epoch": epoch + 1, "elapsed_s": elapsed, **avg}

        if (epoch + 1) % args.eval_every == 0 or (epoch + 1) == args.epochs:
            eval_r = evaluate_checkpoint_r2(model, device, train_loader, val_loader)
            epoch_result["eval"] = eval_r

            logger.info(f"  Enc R² = {eval_r['best_mean_r2']:.4f} ({eval_r['best_alpha']}), "
                        f"k=1 R² = {eval_r['best_k1_r2']:.4f} ({eval_r['best_k1_alpha']}), "
                        f"eff_rank={eval_r['effective_rank']:.1f}/{d_s}")

            for akey in sorted(eval_r["alpha_results"].keys(),
                               key=lambda a: float(a.split("_")[1])):
                enc = eval_r["alpha_results"][akey]["mean"]
                k1 = eval_r["k1_results"][akey]["mean"]
                logger.info(f"    {akey}: enc={enc:.4f}  k1={k1:+.4f}")

            # Checkpoint at the best encoding R² over all alphas
            r2 = eval_r["best_mean_r2"]
            if r2 > results["best_encoding_r2"]:
                results["best_encoding_r2"] = r2
                results["best_epoch"] = epoch + 1
                torch.save(model.state_dict(), ckpt_dir / "best_encoding_r2.pt")

            # Per-alpha checkpoint saving: selected by k=1 R²
            any_alpha_improved = False
            for akey, k1_r2 in eval_r["k1_results"].items():
                mean_k1 = k1_r2["mean"]
                prev = results["best_per_alpha"][akey]
                if mean_k1 > prev["best_k1_r2"]:
                    prev["best_k1_r2"] = mean_k1
                    prev["best_enc_r2"] = eval_r["alpha_results"][akey]["mean"]
                    prev["best_epoch"] = epoch + 1
                    torch.save(model.state_dict(), ckpt_dir / f"best_k1_{akey}.pt")
                    logger.info(f"    >> New best {akey} k1={mean_k1:+.4f} (enc={prev['best_enc_r2']:.4f})")
                    any_alpha_improved = True

            if any_alpha_improved:
                r2_patience_counter = 0
            else:
                r2_patience_counter += 1

        results["epochs"].append(epoch_result)
        logger.info(
            f"Epoch {epoch+1}/{args.epochs} "
            f"loss={avg['loss']:.4f} l2={avg['l2']:.4f} "
            f"var={avg['var']:.4f} cov={avg['cov']:.4f} [{elapsed:.1f}s]"
        )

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


def train_recon_wm(
    config: dict, train_loader, val_loader, args, run_dir: Path,
    config_name: str,
) -> dict:
    d_s = config["d_s"]
    lr = config["lr"]
    lambda_cov = config["lambda_cov"]

    logger.info(f"\n{'='*70}")
    logger.info(f"ReconWM (d_s={d_s}, lr={lr}, λ_cov={lambda_cov})")
    logger.info(f"{'='*70}")

    ckpt_dir = run_dir / "checkpoints" / config_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    vocab_size = tokenizer.vocab_size

    model = ReconWMModel(
        backbone_name="roberta-base", d_s=d_s,
        decoder_d_model=config.get("decoder_d_model", 512),
        decoder_nhead=config.get("decoder_nhead", 8),
        decoder_layers=config.get("decoder_layers", 4),
        vocab_size=vocab_size,
    )
    device = torch.device(args.device)
    model = model.to(device)

    criterion = ReconWMLoss(gamma=0.95, lambda_var=1.0, lambda_cov=lambda_cov)

    for p in model.encoder.backbone.parameters():
        p.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=lr, weight_decay=0.01)

    total_steps = len(train_loader) * args.epochs
    scheduler = LambdaLR(
        optimizer, lr_lambda=warmup_cosine_schedule(50, total_steps),
    )

    results = {
        "config_name": config_name,
        "config": config,
        "epochs": [],
        "best_encoding_r2": -999.0,
        "best_epoch": -1,
        # Per-alpha best tracking: selected by k=1 multi-step R²
        "best_per_alpha": {
            f"alpha_{a}": {"best_k1_r2": -999.0, "best_enc_r2": -999.0, "best_epoch": -1}
            for a in RIDGE_ALPHAS
        },
    }

    r2_patience_counter = 0
    r2_patience = args.r2_patience

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "recon": 0.0, "var": 0.0, "cov": 0.0}
        n_batches = 0

        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            acts = batch["actions"].to(device)
            tg = batch["time_gaps"].to(device)

            B, K_plus_1, L = ids.shape
            K = K_plus_1 - 1

            # Reconstruction target: the first 128 tokens of each tokenized history H_{t+k}, k = 1..K.
            target_tok_ids = ids[:, 1:, :128]
            target_tok_mask = mask[:, 1:, :128]

            s0, preds, logits_list = model(
                ids, mask, acts, tg, target_tok_ids, target_tok_mask,
            )

            tgt_ids_per_step = [target_tok_ids[:, k] for k in range(K)]
            tgt_masks_per_step = [target_tok_mask[:, k] for k in range(K)]

            loss_dict = criterion(
                logits_list, tgt_ids_per_step, tgt_masks_per_step, s0,
            )

            optimizer.zero_grad()
            loss_dict["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            for k_name in running:
                val = loss_dict[k_name]
                running[k_name] += val.item() if isinstance(val, torch.Tensor) else val
            n_batches += 1

        elapsed = time.time() - t0
        avg = {k: v / max(n_batches, 1) for k, v in running.items()}

        epoch_result = {"epoch": epoch + 1, "elapsed_s": elapsed, **avg}

        if (epoch + 1) % args.eval_every == 0 or (epoch + 1) == args.epochs:
            eval_r = evaluate_checkpoint_r2(model, device, train_loader, val_loader)
            epoch_result["eval"] = eval_r

            logger.info(f"  Enc R² = {eval_r['best_mean_r2']:.4f} ({eval_r['best_alpha']}), "
                        f"k=1 R² = {eval_r['best_k1_r2']:.4f} ({eval_r['best_k1_alpha']}), "
                        f"eff_rank={eval_r['effective_rank']:.1f}/{d_s}")

            for akey in sorted(eval_r["alpha_results"].keys(),
                               key=lambda a: float(a.split("_")[1])):
                enc = eval_r["alpha_results"][akey]["mean"]
                k1 = eval_r["k1_results"][akey]["mean"]
                logger.info(f"    {akey}: enc={enc:.4f}  k1={k1:+.4f}")

            # Checkpoint at the best encoding R² over all alphas
            r2 = eval_r["best_mean_r2"]
            if r2 > results["best_encoding_r2"]:
                results["best_encoding_r2"] = r2
                results["best_epoch"] = epoch + 1
                torch.save(model.state_dict(), ckpt_dir / "best_encoding_r2.pt")

            # Per-alpha checkpoint saving: selected by k=1 R²
            any_alpha_improved = False
            for akey, k1_r2 in eval_r["k1_results"].items():
                mean_k1 = k1_r2["mean"]
                prev = results["best_per_alpha"][akey]
                if mean_k1 > prev["best_k1_r2"]:
                    prev["best_k1_r2"] = mean_k1
                    prev["best_enc_r2"] = eval_r["alpha_results"][akey]["mean"]
                    prev["best_epoch"] = epoch + 1
                    torch.save(model.state_dict(), ckpt_dir / f"best_k1_{akey}.pt")
                    logger.info(f"    >> New best {akey} k1={mean_k1:+.4f} (enc={prev['best_enc_r2']:.4f})")
                    any_alpha_improved = True

            if any_alpha_improved:
                r2_patience_counter = 0
            else:
                r2_patience_counter += 1

        results["epochs"].append(epoch_result)
        logger.info(
            f"Epoch {epoch+1}/{args.epochs} "
            f"loss={avg['loss']:.4f} recon={avg['recon']:.4f} "
            f"var={avg['var']:.4f} cov={avg['cov']:.4f} [{elapsed:.1f}s]"
        )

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
    parser = argparse.ArgumentParser(
        description="Train ablation baselines (Finetuned-Rep, ReconWM) "
                    "with Social-JEPA-matched evaluation protocol"
    )
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Maximum epochs (training stops earlier on --r2-patience)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size (matched to Social-JEPA)")
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42,
                        help="Single seed (use --seeds for multi-seed)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Run multiple seeds sequentially (e.g. --seeds 322 456 42 789 7)")
    parser.add_argument("--r2-patience", type=int, default=7,
                        help="Stop after N consecutive evaluations in which no alpha's "
                             "k=1 R² improved (0 disables)")
    parser.add_argument(
        "--configs", nargs="+",
        default=list(CONFIGS.keys()),
        choices=list(CONFIGS.keys()),
    )
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    seeds = args.seeds if args.seeds is not None else [args.seed]
    data_dir = Path(args.data_dir)
    parquet_path = data_dir / "lid1k_observed.parquet"

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    for seed in seeds:
        logger.info(f"\n{'#'*70}")
        logger.info(f"# SEED {seed}")
        logger.info(f"{'#'*70}")

        set_seed(seed)

        run_dir = data_dir / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_ablation_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading dataset from {data_dir}")
        train_ds = LIDDataset.from_parquet(
            parquet_path, tokenizer, K=args.K,
            split_filter="id_train", include_oracle=True,
        )
        val_ds = LIDDataset.from_parquet(
            parquet_path, tokenizer, K=args.K,
            split_filter="id_val", include_oracle=True,
        )

        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            collate_fn=lid_collate_fn, num_workers=0,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            collate_fn=lid_collate_fn, num_workers=0,
        )

        logger.info(f"Train: {len(train_ds)} windows, Val: {len(val_ds)} windows")

        all_results = {}
        for name in args.configs:
            config = CONFIGS[name]
            if config["model_type"] == "finetuned_rep":
                res = train_finetuned_rep(config, train_loader, val_loader, args, run_dir, config_name=name)
            elif config["model_type"] == "recon_wm":
                res = train_recon_wm(config, train_loader, val_loader, args, run_dir, config_name=name)
            else:
                logger.error(f"Unknown model_type: {config['model_type']}")
                continue
            all_results[name] = res

        all_results["_meta"] = {
            "seed": seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "r2_patience": args.r2_patience,
            "K": args.K,
            "ridge_alphas": RIDGE_ALPHAS,
        }
        results_path = run_dir / "ablation_results.json"
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"\nResults saved to {results_path}")

        logger.info("\n" + "=" * 70)
        logger.info(f"SUMMARY (seed={seed})")
        logger.info("=" * 70)
        for name, res in all_results.items():
            if name.startswith("_"):
                continue
            best_k1 = max(
                (v["best_k1_r2"] for v in res["best_per_alpha"].values()),
                default=-999,
            )
            best_k1_alpha = max(
                res["best_per_alpha"].items(),
                key=lambda x: x[1]["best_k1_r2"],
            )
            logger.info(
                f"  {name}: best enc R² = {res['best_encoding_r2']:.4f} "
                f"(ep {res['best_epoch']}), "
                f"best k=1 R² = {best_k1:+.4f} "
                f"({best_k1_alpha[0]}, ep {best_k1_alpha[1]['best_epoch']})"
            )


if __name__ == "__main__":
    main()
