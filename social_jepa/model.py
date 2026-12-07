"""Social-JEPA model components.

- ``SocialJEPAEncoder``: RoBERTa-base + mean pooling + projection.
- ``LatentPredictor``: 3-layer MLP, hidden-space residual.
- ``EMATargetEncoder``: exponential-moving-average copy of the encoder.
- ``SocialJEPALoss``: multi-step L2 + VICReg terms.
- ``SocialJEPA``: full encoder + predictor wrapper.
- ``FinetunedRepLoss`` / ``FinetunedRepModel``: Finetuned-Rep baseline
  (single-step, stop-gradient self-targets, no EMA).
- ``ReconDecoder`` / ``ReconWMLoss`` / ``ReconWMModel``: ReconWM baseline
  (latent predictor + token-reconstruction decoder, no EMA).
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from social_jepa.utils import NUM_ACTIONS


class SocialJEPAEncoder(nn.Module):
    """Online encoder: pretrained Transformer + mean pool + projection.

    Parameters
    ----------
    backbone_name : HuggingFace model id.
    d_s : output embedding dimension.
    dropout_corrupt : per-token dropout probability for text corruption.
    """

    def __init__(
        self,
        backbone_name: str = "roberta-base",
        d_s: int = 256,
        dropout_corrupt: float = 0.15,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden = self.backbone.config.hidden_size  # 768 for roberta-base
        self.projection = nn.Linear(hidden, d_s)
        self.dropout_corrupt = dropout_corrupt
        self.d_s = d_s

    def _corrupt_input_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply independent token dropout (replace with RoBERTa's pad id 1)."""
        if not self.training or self.dropout_corrupt <= 0.0:
            return input_ids
        mask = torch.bernoulli(
            torch.full_like(input_ids, 1.0 - self.dropout_corrupt, dtype=torch.float),
        ).long()
        # Only position 0 (<s>) is always kept; every other position, </s>
        # included, can be dropped. Padding already holds the pad id, so
        # dropping it is a no-op. attention_mask is not changed.
        mask[:, 0] = 1
        corrupted = input_ids * mask + 1 * (1 - mask)  # 1 = <pad>
        return corrupted

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        corrupt: bool = True,
    ) -> torch.Tensor:
        """Encode a batch of tokenized histories.

        Parameters
        ----------
        input_ids : (B, seq_len)
        attention_mask : (B, seq_len)
        corrupt : whether to apply token dropout (training only).

        Returns
        -------
        s : (B, d_s) online embedding.
        """
        if corrupt:
            input_ids = self._corrupt_input_ids(input_ids, attention_mask)

        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = out.last_hidden_state  # (B, L, H)

        # Mean-pool over non-padding positions
        mask_expanded = attention_mask.unsqueeze(-1).float()  # (B, L, 1)
        summed = (hidden_states * mask_expanded).sum(dim=1)
        lengths = mask_expanded.sum(dim=1).clamp(min=1.0)
        pooled = summed / lengths  # (B, H)

        return self.projection(pooled)  # (B, d_s)


class LatentPredictor(nn.Module):
    """Action-conditional latent predictor.

    3-layer MLP with hidden-space residual, GELU activations.

    Parameters
    ----------
    d_s : latent embedding dim.
    d_a : action embedding dim.
    d_delta : time-gap embedding dim.
    hidden : MLP hidden dim.
    num_actions : size of action vocabulary.
    """

    def __init__(
        self,
        d_s: int = 256,
        d_a: int = 64,
        d_delta: int = 32,
        hidden: int = 512,
        num_actions: int = NUM_ACTIONS,
    ):
        super().__init__()
        self.action_embed = nn.Embedding(num_actions, d_a)
        self.time_encoder = nn.Linear(1, d_delta)

        in_dim = d_s + d_a + d_delta

        self.fc_in = nn.Linear(in_dim, hidden)
        self.fc_mid = nn.Linear(hidden, hidden)
        self.fc_out = nn.Linear(hidden, d_s)

        self.residual_proj = nn.Linear(in_dim, hidden) if in_dim != hidden else nn.Identity()
        self.d_s = d_s

    def forward(
        self,
        s: torch.Tensor,
        action: torch.Tensor,
        time_gap: torch.Tensor,
    ) -> torch.Tensor:
        """Single-step prediction.

        Parameters
        ----------
        s : (B, d_s) current latent state.
        action : (B,) int action indices.
        time_gap : (B,) normalized time gaps.

        Returns
        -------
        s_next : (B, d_s) predicted next latent state.
        """
        a_emb = self.action_embed(action)                       # (B, d_a)
        dt_emb = self.time_encoder(time_gap.unsqueeze(-1))      # (B, d_delta)
        x = torch.cat([s, a_emb, dt_emb], dim=-1)               # (B, in_dim)

        residual = self.residual_proj(x)                        # (B, hidden)
        h = F.gelu(self.fc_in(x))                               # (B, hidden)
        h = F.gelu(self.fc_mid(h) + residual)                   # (B, hidden)
        return self.fc_out(h)                                   # (B, d_s)

    def rollout(
        self,
        s0: torch.Tensor,
        actions: torch.Tensor,
        time_gaps: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-step rollout for K steps.

        Parameters
        ----------
        s0 : (B, d_s) initial latent state.
        actions : (B, K) action sequence.
        time_gaps : (B, K) normalized time gaps.

        Returns
        -------
        predictions : (B, K, d_s) predicted latent states ŝ_{t+1}..ŝ_{t+K}.
        """
        B, K = actions.shape
        preds = []
        s = s0
        for k in range(K):
            s = self.forward(s, actions[:, k], time_gaps[:, k])
            preds.append(s)
        return torch.stack(preds, dim=1)  # (B, K, d_s)


class EMATargetEncoder:
    """Exponential-moving-average target encoder (not an nn.Module).

    Maintains a frozen copy of a ``SocialJEPAEncoder`` updated via
    ψ ← τψ + (1−τ)φ.

    Parameters
    ----------
    online_encoder : the gradient-updated encoder.
    tau_base : initial EMA coefficient.
    tau_final : final EMA coefficient.
    total_steps : number of training steps for cosine schedule.
    """

    def __init__(
        self,
        online_encoder: SocialJEPAEncoder,
        tau_base: float = 0.996,
        tau_final: float = 0.9999,
        total_steps: int = 10_000,
    ):
        self.target = copy.deepcopy(online_encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.tau_base = tau_base
        self.tau_final = tau_final
        self.total_steps = max(total_steps, 1)
        self._step = 0

    @property
    def tau(self) -> float:
        """Current EMA coefficient (cosine schedule)."""
        progress = min(self._step / self.total_steps, 1.0)
        return self.tau_final - (self.tau_final - self.tau_base) * (
            1.0 + math.cos(math.pi * progress)
        ) / 2.0

    @torch.no_grad()
    def update(self, online_encoder: SocialJEPAEncoder) -> None:
        """Perform one EMA update step."""
        tau = self.tau
        for p_tgt, p_onl in zip(
            self.target.parameters(), online_encoder.parameters()
        ):
            p_tgt.data.mul_(tau).add_(p_onl.data, alpha=1.0 - tau)
        self._step += 1

    @torch.no_grad()
    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Stop-gradient target embeddings.

        Asymmetric augmentation: target is never corrupted, so the
        predictor matches clean targets (consistent with the eval probe).
        """
        return self.target(input_ids, attention_mask, corrupt=False)

    def to(self, device: torch.device) -> "EMATargetEncoder":
        self.target = self.target.to(device)
        return self

    def state_dict(self) -> dict:
        return {
            "target": self.target.state_dict(),
            "step": self._step,
            "tau_base": self.tau_base,
            "tau_final": self.tau_final,
            "total_steps": self.total_steps,
        }

    def load_state_dict(self, d: dict) -> None:
        self.target.load_state_dict(d["target"])
        self._step = d["step"]
        self.tau_base = d["tau_base"]
        self.tau_final = d["tau_final"]
        self.total_steps = d["total_steps"]


class SocialJEPALoss(nn.Module):
    r"""Combined JEPA + VICReg loss.

    .. math::
        \mathcal{L} = \mathcal{L}_\text{JEPA}
                     + \lambda_\text{var} \mathcal{L}_\text{var}
                     + \lambda_\text{cov} \mathcal{L}_\text{cov}

    Parameters
    ----------
    gamma : horizon discount.
    lambda_var : weight for variance regularization.
    lambda_cov : weight for covariance regularization.
    eps_var : floor ε on the per-dimension standard deviation (hinge target).
    """

    def __init__(
        self,
        gamma: float = 0.95,
        lambda_var: float = 1.0,
        lambda_cov: float = 0.04,
        eps_var: float = 1.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.eps_var = eps_var

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        online_embeddings: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute the combined loss.

        Parameters
        ----------
        predictions : (B, K, d_s) predicted ŝ_{t+k} from rollout.
        targets : (B, K, d_s) stop-gradient EMA targets s^tgt_{t+k}.
        online_embeddings : (B, d_s) online embeddings s_t (for VICReg).

        Returns
        -------
        dict with keys ``loss``, ``jepa``, ``var``, ``cov``.
        """
        B, K, d_s = predictions.shape

        # JEPA loss: γ^k weighted L2
        weights = torch.tensor(
            [self.gamma ** k for k in range(1, K + 1)],
            device=predictions.device,
            dtype=predictions.dtype,
        )  # (K,)
        per_step_mse = (predictions - targets).pow(2).mean(dim=-1)  # (B, K)
        jepa = (per_step_mse * weights.unsqueeze(0)).sum(dim=-1).mean()

        var_loss = self._variance_loss(online_embeddings)
        cov_loss = self._covariance_loss(online_embeddings)

        total = (
            jepa
            + self.lambda_var * var_loss
            + self.lambda_cov * cov_loss
        )

        return {
            "loss": total,
            "jepa": jepa.detach(),
            "var": var_loss.detach(),
            "cov": cov_loss.detach(),
        }

    def _variance_loss(self, z: torch.Tensor) -> torch.Tensor:
        """Per-dimension hinge on standard deviation."""
        std = z.std(dim=0)  # (d_s,)
        return F.relu(self.eps_var - std).mean()

    def _covariance_loss(self, z: torch.Tensor) -> torch.Tensor:
        """Off-diagonal covariance penalty."""
        B, d = z.shape
        z_centered = z - z.mean(dim=0, keepdim=True)
        cov = (z_centered.T @ z_centered) / max(B - 1, 1)  # (d, d)
        off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        return off_diag / d


class SocialJEPA(nn.Module):
    """Full Social-JEPA model combining encoder + predictor.

    The EMA target encoder is managed externally (not an nn.Module)
    and updated via ``ema.update(model.encoder)`` after each step.
    """

    def __init__(
        self,
        backbone_name: str = "roberta-base",
        d_s: int = 64,
        d_a: int = 64,
        d_delta: int = 32,
        hidden: int = 512,
        dropout_corrupt: float = 0.15,
        num_actions: int = NUM_ACTIONS,
    ):
        super().__init__()
        self.encoder = SocialJEPAEncoder(
            backbone_name=backbone_name,
            d_s=d_s,
            dropout_corrupt=dropout_corrupt,
        )
        self.predictor = LatentPredictor(
            d_s=d_s,
            d_a=d_a,
            d_delta=d_delta,
            hidden=hidden,
            num_actions=num_actions,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        actions: torch.Tensor,
        time_gaps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode the anchor history and produce K-step rollout predictions.

        Parameters
        ----------
        input_ids : (B, K+1, L) padded token ids for H_t..H_{t+K}.
        attention_mask : (B, K+1, L)
        actions : (B, K) actions A_t..A_{t+K-1}.
        time_gaps : (B, K) normalized time gaps.

        Returns
        -------
        online_s0 : (B, d_s) online embedding of H_t.
        predictions : (B, K, d_s) predicted ŝ_{t+1}..ŝ_{t+K}.
        """
        s0 = self.encoder(input_ids[:, 0], attention_mask[:, 0], corrupt=True)
        predictions = self.predictor.rollout(s0, actions, time_gaps)
        return s0, predictions


# Finetuned-Rep baseline

class FinetunedRepLoss(nn.Module):
    """Single-step L2 + VICReg loss, no EMA targets.

    Target is stop-gradient from the *same* encoder (not an EMA copy).
    """

    def __init__(
        self,
        lambda_var: float = 1.0,
        lambda_cov: float = 0.04,
        eps_var: float = 1.0,
    ):
        super().__init__()
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.eps_var = eps_var

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        online_embeddings: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Single-step L2 + VICReg.

        Parameters
        ----------
        prediction : (B, d_s) predicted ŝ_{t+1}.
        target : (B, d_s) stop-gradient encoder output for H_{t+1}.
        online_embeddings : (B, d_s) s_t for VICReg.
        """
        l2_loss = (prediction - target.detach()).pow(2).mean()

        std = online_embeddings.std(dim=0)
        var_loss = F.relu(self.eps_var - std).mean()

        B, d = online_embeddings.shape
        z_c = online_embeddings - online_embeddings.mean(dim=0, keepdim=True)
        cov = (z_c.T @ z_c) / max(B - 1, 1)
        off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        cov_loss = off_diag / d

        total = l2_loss + self.lambda_var * var_loss + self.lambda_cov * cov_loss
        return {
            "loss": total,
            "l2": l2_loss.detach(),
            "var": var_loss.detach(),
            "cov": cov_loss.detach(),
        }


class FinetunedRepModel(nn.Module):
    """Encoder + single-step latent predictor with stop-gradient self-targets.

    Trained single-step, rolled out K-step at eval time.
    """

    def __init__(
        self,
        backbone_name: str = "roberta-base",
        d_s: int = 64,
        d_a: int = 64,
        d_delta: int = 32,
        hidden: int = 512,
        dropout_corrupt: float = 0.15,
        num_actions: int = NUM_ACTIONS,
    ):
        super().__init__()
        self.encoder = SocialJEPAEncoder(
            backbone_name=backbone_name,
            d_s=d_s,
            dropout_corrupt=dropout_corrupt,
        )
        self.predictor = LatentPredictor(
            d_s=d_s, d_a=d_a, d_delta=d_delta,
            hidden=hidden, num_actions=num_actions,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        actions: torch.Tensor,
        time_gaps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward: encode H_t and H_{t+1}, predict ŝ_{t+1}.

        Parameters
        ----------
        input_ids : (B, K+1, L); only steps 0 and 1 are used.
        attention_mask : (B, K+1, L)
        actions : (B, K); only column 0 is used.
        time_gaps : (B, K); only column 0 is used.

        Returns
        -------
        s0 : (B, d_s) online embedding of H_t.
        prediction : (B, d_s) predicted ŝ_{t+1}.
        target : (B, d_s) stop-gradient encoding of H_{t+1}.
        """
        s0 = self.encoder(input_ids[:, 0], attention_mask[:, 0], corrupt=True)
        prediction = self.predictor(s0, actions[:, 0], time_gaps[:, 0])

        with torch.no_grad():
            target = self.encoder(
                input_ids[:, 1], attention_mask[:, 1], corrupt=False,
            )

        return s0, prediction, target


# ReconWM baseline

class ReconDecoder(nn.Module):
    """Causal Transformer decoder that reconstructs the step-k target
    tokens from a predicted latent ŝ_{t+k} via cross-attention.
    """

    def __init__(
        self,
        d_s: int = 64,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        vocab_size: int = 50265,
        max_seq_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.latent_proj = nn.Linear(d_s, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers,
        )
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        nn.init.normal_(self.token_embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.02)

    def forward(
        self,
        latent: torch.Tensor,
        target_ids: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute reconstruction logits.

        Parameters
        ----------
        latent : (B, d_s) predicted latent state.
        target_ids : (B, T) token IDs for teacher-forced decoding.
        target_mask : (B, T) attention mask.

        Returns
        -------
        logits : (B, T, vocab_size)
        """
        B, T = target_ids.shape

        memory = self.latent_proj(latent).unsqueeze(1)

        positions = torch.arange(T, device=target_ids.device).unsqueeze(0)
        tok_emb = self.token_embed(target_ids) + self.pos_embed(positions)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            T, device=target_ids.device,
        )
        tgt_key_padding_mask = ~target_mask.bool()

        decoded = self.transformer(
            tgt=tok_emb,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )

        return self.output_proj(decoded)


class ReconWMLoss(nn.Module):
    r"""Multi-step reconstruction loss + VICReg (no EMA).

    .. math::
        \mathcal{L} = \sum_k \gamma^k [-\log P_D(X_k | \hat{s}_{t+k})]
                     + \lambda_{var} L_{var} + \lambda_{cov} L_{cov}

    X_k are the target token ids for step k = 1..K (see ``ReconWMModel``).
    The log-likelihood term is averaged over the predicted non-padding
    tokens of each sample.
    """

    def __init__(
        self,
        gamma: float = 0.95,
        lambda_var: float = 1.0,
        lambda_cov: float = 0.04,
        eps_var: float = 1.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.eps_var = eps_var

    def forward(
        self,
        logits_per_step: List[torch.Tensor],
        target_ids_per_step: List[torch.Tensor],
        target_masks_per_step: List[torch.Tensor],
        online_embeddings: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        K = len(logits_per_step)
        recon_loss = torch.tensor(0.0, device=online_embeddings.device)

        for k in range(K):
            logits = logits_per_step[k]
            ids = target_ids_per_step[k]
            mask = target_masks_per_step[k]

            B, T, V = logits.shape
            ce = F.cross_entropy(
                logits[:, :-1].reshape(-1, V),
                ids[:, 1:].reshape(-1),
                reduction="none",
            )
            ce = ce.view(B, T - 1)
            valid = mask[:, 1:].float()
            per_sample = (ce * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
            recon_loss = recon_loss + (self.gamma ** (k + 1)) * per_sample.mean()

        std = online_embeddings.std(dim=0)
        var_loss = F.relu(self.eps_var - std).mean()

        B, d = online_embeddings.shape
        z_c = online_embeddings - online_embeddings.mean(dim=0, keepdim=True)
        cov = (z_c.T @ z_c) / max(B - 1, 1)
        off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        cov_loss = off_diag / d

        total = recon_loss + self.lambda_var * var_loss + self.lambda_cov * cov_loss
        return {
            "loss": total,
            "recon": recon_loss.detach(),
            "var": var_loss.detach(),
            "cov": cov_loss.detach(),
        }


class ReconWMModel(nn.Module):
    """Reconstruction World Model: encoder + latent predictor +
    Transformer decoder, trained with cross-entropy text reconstruction.
    No EMA target encoder.

    The target token ids for steps 1..K are supplied by the caller.
    ``scripts/train_ablation_baselines.py`` passes the first 128 tokens of
    each tokenized history H_{t+k}. Histories start at turn 0, so once a
    history exceeds 128 tokens this target is the opening of the dialogue.
    """

    def __init__(
        self,
        backbone_name: str = "roberta-base",
        d_s: int = 64,
        d_a: int = 64,
        d_delta: int = 32,
        hidden: int = 512,
        dropout_corrupt: float = 0.15,
        num_actions: int = NUM_ACTIONS,
        decoder_d_model: int = 512,
        decoder_nhead: int = 8,
        decoder_layers: int = 4,
        vocab_size: int = 50265,
    ):
        super().__init__()
        self.encoder = SocialJEPAEncoder(
            backbone_name=backbone_name,
            d_s=d_s,
            dropout_corrupt=dropout_corrupt,
        )
        self.predictor = LatentPredictor(
            d_s=d_s, d_a=d_a, d_delta=d_delta,
            hidden=hidden, num_actions=num_actions,
        )
        self.decoder = ReconDecoder(
            d_s=d_s, d_model=decoder_d_model, nhead=decoder_nhead,
            num_layers=decoder_layers, vocab_size=vocab_size,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        actions: torch.Tensor,
        time_gaps: torch.Tensor,
        target_token_ids: Optional[torch.Tensor] = None,
        target_token_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
        """Encode, rollout, and optionally decode for reconstruction.

        Parameters
        ----------
        input_ids : (B, K+1, L) history tokens.
        attention_mask : (B, K+1, L)
        actions : (B, K) action indices.
        time_gaps : (B, K) normalized time gaps.
        target_token_ids : (B, K, T) target token ids for steps 1..K
            (see class docstring).
        target_token_mask : (B, K, T) attention masks.

        Returns
        -------
        s0 : (B, d_s) online embedding.
        predictions : (B, K, d_s) rollout predictions.
        logits_per_step : list of K (B, T, V) tensors (if targets given).
        """
        s0 = self.encoder(input_ids[:, 0], attention_mask[:, 0], corrupt=True)
        predictions = self.predictor.rollout(s0, actions, time_gaps)

        logits_per_step = None
        if target_token_ids is not None:
            B, K, T = target_token_ids.shape
            logits_per_step = []
            for k in range(K):
                logits = self.decoder(
                    predictions[:, k], target_token_ids[:, k],
                    target_token_mask[:, k],
                )
                logits_per_step.append(logits)

        return s0, predictions, logits_per_step
