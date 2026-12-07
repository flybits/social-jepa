#!/usr/bin/env python
"""Supervised encoder positive control: how much of oracle Z the text carries.

Encodes each anchor-step history with RoBERTa-base (mean-pooled, 768-dim),
predicts oracle Z, and reports ID-val R² on the six dynamic coordinates for:
  1. frozen encoder + Ridge probe (alpha in RIDGE_ALPHAS);
  2. with --finetune, fine-tuned encoder + linear head trained with MSE loss.

The Ridge alpha and the fine-tuning epoch are both selected on ID-val, the
split the R² is reported on.

Results saved to <data-dir>/supervised_control_results.json.

Usage:
    python scripts/supervised_control.py --data-dir data/lid1k_v1 --device cuda
    python scripts/supervised_control.py --data-dir data/lid1k_v1 --device mps
    python scripts/supervised_control.py --data-dir data/lid1k_v1 --device cuda --finetune
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.dataset import LIDDataset, lid_collate_fn
from social_jepa.utils import DYNAMIC_NAMES, LATENT_DIM, NUM_DYNAMIC, NUM_TRAITS, resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("supervised_control")

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]


# Method 1: frozen RoBERTa + Ridge probe

def extract_roberta_embeddings(
    loader: DataLoader,
    backbone: nn.Module,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract mean-pooled RoBERTa embeddings and oracle Z for anchor steps."""
    backbone.eval()
    all_emb, all_Z = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)

            # Encode anchor step (t=0)
            out = backbone(input_ids=input_ids[:, 0], attention_mask=attn_mask[:, 0])
            hidden = out.last_hidden_state  # (B, L, 768)

            mask_exp = attn_mask[:, 0].unsqueeze(-1).float()
            pooled = (hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1.0)

            all_emb.append(pooled.cpu().numpy())
            if "oracle_Z" in batch:
                all_Z.append(batch["oracle_Z"][:, 0].numpy())

    return np.concatenate(all_emb), np.concatenate(all_Z)


def run_frozen_ridge(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> dict:
    """Frozen RoBERTa (768-dim) + Ridge probe → Z."""
    from transformers import AutoModel

    logger.info("Loading frozen RoBERTa-base...")
    backbone = AutoModel.from_pretrained("roberta-base").to(device)

    logger.info("Extracting train embeddings...")
    train_emb, train_Z = extract_roberta_embeddings(train_loader, backbone, device)
    logger.info("Extracting val embeddings...")
    val_emb, val_Z = extract_roberta_embeddings(val_loader, backbone, device)

    logger.info(f"Train: {train_emb.shape}, Val: {val_emb.shape}")

    results = {}
    for alpha in RIDGE_ALPHAS:
        probe = Ridge(alpha=alpha)
        probe.fit(train_emb, train_Z)
        preds = probe.predict(val_emb)

        r2_per_coord = {}
        for j in range(NUM_DYNAMIC):
            name = DYNAMIC_NAMES[j]
            r2_per_coord[name] = float(
                r2_score(val_Z[:, NUM_TRAITS + j], preds[:, NUM_TRAITS + j])
            )
        r2_per_coord["mean"] = float(np.mean(
            [v for k, v in r2_per_coord.items() if k != "mean"]
        ))
        results[f"alpha_{alpha}"] = r2_per_coord
        logger.info(f"  Ridge α={alpha}: mean R² = {r2_per_coord['mean']:.4f}")

    best_alpha = max(results, key=lambda k: results[k]["mean"])
    return {
        "method": "FrozenRoBERTa+Ridge",
        "embedding_dim": 768,
        "alpha_results": results,
        "best_alpha": best_alpha,
        "best_mean_r2": results[best_alpha]["mean"],
        "best_per_coord": results[best_alpha],
    }


# Method 2: fine-tuned RoBERTa + linear head, MSE loss

class SupervisedEncoder(nn.Module):
    """RoBERTa + mean pool + linear head → Z prediction."""

    def __init__(self, backbone_name: str = "roberta-base"):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden = self.backbone.config.hidden_size
        self.head = nn.Linear(hidden, LATENT_DIM)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        mask_exp = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)  # (B, LATENT_DIM)


def run_supervised_finetuned(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 2e-5,
) -> dict:
    """Fine-tune a supervised encoder (MSE loss) and evaluate."""
    logger.info(f"Training supervised encoder ({epochs} epochs, lr={lr})...")

    model = SupervisedEncoder().to(device)

    backbone_params = list(model.backbone.parameters())
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr},
        {"params": head_params, "lr": lr * 5},
    ], weight_decay=0.01)

    best_val_loss = float("inf")
    best_epoch = -1
    history = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        n_train = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            oracle_Z = batch["oracle_Z"][:, 0].to(device)  # anchor step

            pred_Z = model(input_ids[:, 0], attn_mask[:, 0])
            loss = nn.functional.mse_loss(pred_Z, oracle_Z)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * input_ids.shape[0]
            n_train += input_ids.shape[0]

        train_loss = train_loss_sum / max(n_train, 1)

        model.eval()
        val_preds, val_true = [], []
        val_loss_sum = 0.0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                oracle_Z = batch["oracle_Z"][:, 0].to(device)

                pred_Z = model(input_ids[:, 0], attn_mask[:, 0])
                loss = nn.functional.mse_loss(pred_Z, oracle_Z)

                val_loss_sum += loss.item() * input_ids.shape[0]
                n_val += input_ids.shape[0]
                val_preds.append(pred_Z.cpu().numpy())
                val_true.append(oracle_Z.cpu().numpy())

        val_loss = val_loss_sum / max(n_val, 1)
        val_preds_np = np.concatenate(val_preds)
        val_true_np = np.concatenate(val_true)

        # R² on the dynamic coordinates only (Z holds the traits first)
        r2_per_coord = {}
        for j in range(NUM_DYNAMIC):
            name = DYNAMIC_NAMES[j]
            r2_per_coord[name] = float(
                r2_score(val_true_np[:, NUM_TRAITS + j], val_preds_np[:, NUM_TRAITS + j])
            )
        r2_per_coord["mean"] = float(np.mean(
            [v for k, v in r2_per_coord.items() if k != "mean"]
        ))

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "r2": r2_per_coord,
        }
        history.append(epoch_result)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_r2 = r2_per_coord.copy()

        logger.info(
            f"  Epoch {epoch+1}/{epochs}  train_loss={train_loss:.6f}  "
            f"val_loss={val_loss:.6f}  R²={r2_per_coord['mean']:.4f}"
        )

    return {
        "method": "Supervised_finetuned",
        "epochs": epochs,
        "lr": lr,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_mean_r2": best_r2["mean"],
        "best_per_coord": best_r2,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Supervised encoder positive control")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--finetune", action="store_true",
                        help="Also fine-tune the encoder (slower)")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Epochs for --finetune")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    data_dir = Path(args.data_dir)
    parquet_path = data_dir / "lid1k_observed.parquet"
    if not parquet_path.exists():
        logger.error(f"Parquet file not found: {parquet_path}")
        sys.exit(1)

    logger.info("Loading tokenizer and datasets...")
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

    device = torch.device(args.device)
    all_results = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "experiment": "supervised_positive_control",
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "methods": {},
    }

    logger.info("\n" + "=" * 70)
    logger.info("METHOD 1: Frozen RoBERTa + Ridge probe")
    logger.info("=" * 70)
    frozen_ridge = run_frozen_ridge(train_loader, val_loader, device)
    all_results["methods"]["FrozenRoBERTa+Ridge"] = frozen_ridge

    if args.finetune:
        logger.info("\n" + "=" * 70)
        logger.info("METHOD 2: Fine-tuned RoBERTa + linear head (MSE)")
        logger.info("=" * 70)
        finetuned_mse = run_supervised_finetuned(
            train_loader, val_loader, device,
            epochs=args.epochs, lr=2e-5,
        )
        all_results["methods"]["Supervised_finetuned"] = finetuned_mse

    results_path = data_dir / "supervised_control_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nSaved results to {results_path}")

    print("\n" + "=" * 70)
    print("SUPERVISED POSITIVE CONTROL: RESULTS")
    print("=" * 70)

    for name, result in all_results["methods"].items():
        print(f"\n  {name}:")
        if "best_alpha" in result:
            print(f"    Best Ridge α: {result['best_alpha']}")
        if "best_epoch" in result:
            print(f"    Best epoch: {result['best_epoch']}")
        print(f"    Mean R²: {result['best_mean_r2']:.4f}")
        print("    Per-coordinate:")
        for coord, val in result["best_per_coord"].items():
            if coord != "mean":
                print(f"      {coord:15s}: {val:.4f}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
