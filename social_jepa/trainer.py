"""Social-JEPA training loop.

Handles:
- Differential learning rates (lower for pretrained encoder layers).
- Linear warmup + cosine annealing schedule.
- EMA target-encoder updates.
- Checkpoint saving.
- Logging of loss components.

``scripts/train_experiment.py`` drives the epoch, validation, encoding and
checkpoint methods; it stops and selects checkpoints on ID-val k=1 R² and
computes the collapse diagnostics.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from social_jepa.model import (
    EMATargetEncoder,
    SocialJEPA,
    SocialJEPALoss,
)

logger = logging.getLogger("social_jepa.trainer")


@dataclass
class TrainConfig:
    lr: float = 1e-4
    encoder_lr_factor: float = 0.0  # backbone LR = lr * factor; 0 freezes the backbone
    weight_decay: float = 0.01
    warmup_steps: int = 50
    max_epochs: int = 50
    batch_size: int = 32
    grad_accum_steps: int = 1

    # EMA
    tau_base: float = 0.996
    tau_final: float = 0.9999

    # Loss
    gamma: float = 0.95
    lambda_var: float = 1.0
    lambda_cov: float = 0.04
    eps_var: float = 1.0

    # Rollout
    K: int = 5

    # I/O
    checkpoint_dir: str = "checkpoints"
    log_every: int = 50


def _warmup_cosine_schedule(
    warmup_steps: int,
    total_steps: int,
):
    """LR multiplier: linear warmup, then cosine decay to 0 at ``total_steps``."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


class SocialJEPATrainer:
    """End-to-end trainer."""

    def __init__(
        self,
        model: SocialJEPA,
        cfg: TrainConfig,
        device: torch.device | str = "cpu",
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = torch.device(device)

        self.criterion = SocialJEPALoss(
            gamma=cfg.gamma,
            lambda_var=cfg.lambda_var,
            lambda_cov=cfg.lambda_cov,
            eps_var=cfg.eps_var,
        )

        # Set by scripts/train_experiment.py.
        self.ema: Optional[EMATargetEncoder] = None

        encoder_params = list(model.encoder.backbone.parameters())
        encoder_param_ids = {id(p) for p in encoder_params}
        other_params = [p for p in model.parameters() if id(p) not in encoder_param_ids]

        if cfg.encoder_lr_factor == 0.0:
            for p in encoder_params:
                p.requires_grad = False
            self.optimizer = AdamW(
                [{"params": other_params, "lr": cfg.lr}],
                weight_decay=cfg.weight_decay,
            )
        else:
            self.optimizer = AdamW(
                [
                    {"params": encoder_params, "lr": cfg.lr * cfg.encoder_lr_factor},
                    {"params": other_params, "lr": cfg.lr},
                ],
                weight_decay=cfg.weight_decay,
            )

        self.scheduler: Optional[LambdaLR] = None
        self.global_step = 0

    def _train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        cfg = self.cfg
        running = {"loss": 0.0, "jepa": 0.0, "var": 0.0, "cov": 0.0}
        n_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(loader):
            metrics = self._train_step(batch)

            for k in running:
                running[k] += metrics[k]
            n_batches += 1

            if (batch_idx + 1) % cfg.grad_accum_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.ema.update(self.model.encoder)
                self.global_step += 1

                if self.global_step % cfg.log_every == 0:
                    avg = {k: v / n_batches for k, v in running.items()}
                    logger.info(
                        f"step={self.global_step} loss={avg['loss']:.4f}"
                    )

        return {k: v / max(n_batches, 1) for k, v in running.items()}

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        input_ids = batch["input_ids"].to(self.device)
        attn_mask = batch["attention_mask"].to(self.device)
        actions = batch["actions"].to(self.device)
        time_gaps = batch["time_gaps"].to(self.device)

        B, K_plus_1, L = input_ids.shape
        K = K_plus_1 - 1

        s0, predictions = self.model(input_ids, attn_mask, actions, time_gaps)

        # Target embeddings for steps t+1 .. t+K
        with torch.no_grad():
            targets = []
            for k in range(1, K + 1):
                tgt = self.ema.encode(input_ids[:, k], attn_mask[:, k])
                targets.append(tgt)
            targets = torch.stack(targets, dim=1)  # (B, K, d_s)

        loss_dict = self.criterion(predictions, targets, s0)
        loss = loss_dict["loss"] / self.cfg.grad_accum_steps
        loss.backward()

        return {
            "loss": loss_dict["loss"].item(),
            "jepa": loss_dict["jepa"].item(),
            "var": loss_dict["var"].item(),
            "cov": loss_dict["cov"].item(),
        }

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        n = 0
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attn_mask = batch["attention_mask"].to(self.device)
            actions = batch["actions"].to(self.device)
            time_gaps = batch["time_gaps"].to(self.device)
            K = actions.shape[1]

            s0, predictions = self.model(input_ids, attn_mask, actions, time_gaps)

            targets = []
            for k in range(1, K + 1):
                tgt = self.ema.encode(input_ids[:, k], attn_mask[:, k])
                targets.append(tgt)
            targets_t = torch.stack(targets, dim=1)

            loss_dict = self.criterion(predictions, targets_t, s0)
            total_loss += loss_dict["loss"].item() * input_ids.shape[0]
            n += input_ids.shape[0]

        return total_loss / max(n, 1)

    def save_checkpoint(self, tag: str = "latest") -> Path:
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"social_jepa_{tag}.pt"

        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "cfg": self.cfg,
        }
        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        if self.scheduler is not None:
            state["scheduler"] = self.scheduler.state_dict()

        torch.save(state, path)
        logger.info(f"Saved checkpoint to {path}")
        return path

    def save_eval_checkpoint(self, tag: str) -> Path:
        """Save a model-only checkpoint for evaluation.

        Omits optimizer, scheduler and EMA state. Loadable by
        ``load_model_from_checkpoint`` in ``scripts/eval_multistep.py``.
        """
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"social_jepa_{tag}.pt"
        state = {
            "model": self.model.state_dict(),
            "global_step": self.global_step,
            "cfg": self.cfg,
        }
        torch.save(state, path)
        return path

    @torch.no_grad()
    def encode_dataset(
        self,
        loader: DataLoader,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce encoder embeddings and oracle Z for an entire dataset.

        Returns (embeddings, oracle_Z) both on CPU.
        """
        self.model.eval()
        all_emb, all_Z = [], []
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attn_mask = batch["attention_mask"].to(self.device)
            # Encode anchor step only (t=0 of each window)
            s = self.model.encoder(input_ids[:, 0], attn_mask[:, 0], corrupt=False)
            all_emb.append(s.cpu())
            if "oracle_Z" in batch:
                all_Z.append(batch["oracle_Z"][:, 0].cpu())

        embeddings = torch.cat(all_emb, dim=0)
        oracle_Z = torch.cat(all_Z, dim=0) if all_Z else torch.empty(0)
        return embeddings, oracle_Z

    @torch.no_grad()
    def encode_and_predict_k1(
        self,
        loader: DataLoader,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode k=0 embeddings and run predictor one step (k=1).

        Returns (emb_k0, oracle_Z_k0, pred_k1, oracle_Z_k1) all on CPU.
        """
        self.model.eval()
        all_emb, all_Z0, all_pred, all_Z1 = [], [], [], []
        for batch in loader:
            ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            actions = batch["actions"].to(self.device)
            tg = batch["time_gaps"].to(self.device)

            s0 = self.model.encoder(ids[:, 0], mask[:, 0], corrupt=False)
            s1_pred = self.model.predictor(s0, actions[:, 0], tg[:, 0])

            all_emb.append(s0.cpu())
            all_pred.append(s1_pred.cpu())
            all_Z0.append(batch["oracle_Z"][:, 0])
            all_Z1.append(batch["oracle_Z"][:, 1])

        return (
            torch.cat(all_emb),
            torch.cat(all_Z0),
            torch.cat(all_pred),
            torch.cat(all_Z1),
        )
