"""Tests for the Social-JEPA model components (model.py) and the dataset.py
history-truncation and collate helpers.

These tests use small/mock models to verify shapes, loss properties, and
that a few optimizer steps lower the loss, without downloading pretrained
weights.
"""


import torch
import torch.nn as nn

from social_jepa.dataset import truncate_history, lid_collate_fn
from social_jepa.model import (
    EMATargetEncoder,
    LatentPredictor,
    SocialJEPA,
    SocialJEPAEncoder,
    SocialJEPALoss,
)


class _TinyBackbone(nn.Module):
    """Minimal stand-in for a Transformer backbone."""

    class _Config:
        hidden_size = 32

    def __init__(self):
        super().__init__()
        self.config = self._Config()
        self.embed = nn.Embedding(100, self.config.hidden_size)

    def forward(self, input_ids, attention_mask=None):
        class _Out:
            pass
        o = _Out()
        o.last_hidden_state = self.embed(input_ids)
        return o


def _make_tiny_encoder(d_s=16):
    enc = SocialJEPAEncoder.__new__(SocialJEPAEncoder)
    nn.Module.__init__(enc)
    enc.backbone = _TinyBackbone()
    enc.projection = nn.Linear(32, d_s)
    enc.dropout_corrupt = 0.15
    enc.d_s = d_s
    return enc


def _make_tiny_model(d_s=16, d_a=8, d_delta=4, hidden=32):
    model = SocialJEPA.__new__(SocialJEPA)
    nn.Module.__init__(model)
    model.encoder = _make_tiny_encoder(d_s)
    model.predictor = LatentPredictor(
        d_s=d_s, d_a=d_a, d_delta=d_delta, hidden=hidden,
    )
    return model


class TestTruncateHistory:
    def test_short_sequence_unchanged(self):
        ids = list(range(50))
        assert truncate_history(ids, k_init=128, k_recent=384) == ids

    def test_long_sequence_truncated(self):
        ids = list(range(1000))
        result = truncate_history(ids, k_init=128, k_recent=384)
        assert len(result) == 512
        assert result[:128] == ids[:128]
        assert result[128:] == ids[-384:]

    def test_exact_boundary(self):
        ids = list(range(512))
        assert truncate_history(ids, k_init=128, k_recent=384) == ids


class TestEncoder:
    def test_output_shape(self):
        enc = _make_tiny_encoder(d_s=16)
        ids = torch.randint(0, 100, (4, 20))
        mask = torch.ones(4, 20, dtype=torch.long)
        out = enc(ids, mask, corrupt=False)
        assert out.shape == (4, 16)

    def test_corrupt_changes_input(self):
        enc = _make_tiny_encoder(d_s=16)
        enc.train()
        ids = torch.randint(2, 100, (4, 50))
        mask = torch.ones(4, 50, dtype=torch.long)
        corrupted = enc._corrupt_input_ids(ids, mask)
        assert corrupted.shape == ids.shape
        # CLS position (0) should be preserved
        assert (corrupted[:, 0] == ids[:, 0]).all()

    def test_no_corrupt_in_eval(self):
        enc = _make_tiny_encoder(d_s=16)
        enc.eval()
        ids = torch.randint(2, 100, (4, 20))
        mask = torch.ones(4, 20, dtype=torch.long)
        corrupted = enc._corrupt_input_ids(ids, mask)
        assert (corrupted == ids).all()


class TestPredictor:
    def test_single_step_shape(self):
        pred = LatentPredictor(d_s=16, d_a=8, d_delta=4, hidden=32)
        s = torch.randn(4, 16)
        a = torch.randint(0, 8, (4,))
        dt = torch.rand(4)
        out = pred(s, a, dt)
        assert out.shape == (4, 16)

    def test_rollout_shape(self):
        pred = LatentPredictor(d_s=16, d_a=8, d_delta=4, hidden=32)
        s0 = torch.randn(4, 16)
        actions = torch.randint(0, 8, (4, 5))
        tg = torch.rand(4, 5)
        out = pred.rollout(s0, actions, tg)
        assert out.shape == (4, 5, 16)

    def test_rollout_is_sequential(self):
        pred = LatentPredictor(d_s=16, d_a=8, d_delta=4, hidden=32)
        s0 = torch.randn(1, 16)
        actions = torch.randint(0, 8, (1, 3))
        tg = torch.rand(1, 3)

        rollout = pred.rollout(s0, actions, tg)
        s1 = pred(s0, actions[:, 0], tg[:, 0])
        assert torch.allclose(rollout[:, 0], s1, atol=1e-6)


class TestEMA:
    def test_initial_copy(self):
        enc = _make_tiny_encoder(d_s=16)
        ema = EMATargetEncoder(enc, tau_base=0.996, tau_final=0.9999, total_steps=100)
        for p_tgt, p_onl in zip(ema.target.parameters(), enc.parameters()):
            assert torch.allclose(p_tgt, p_onl)

    def test_update_moves_toward_online(self):
        enc = _make_tiny_encoder(d_s=16)
        ema = EMATargetEncoder(enc, tau_base=0.0, tau_final=0.0, total_steps=1)
        # tau=0 means full copy
        with torch.no_grad():
            for p in enc.parameters():
                p.add_(torch.randn_like(p))
        ema.update(enc)
        for p_tgt, p_onl in zip(ema.target.parameters(), enc.parameters()):
            assert torch.allclose(p_tgt, p_onl, atol=1e-6)

    def test_tau_schedule(self):
        enc = _make_tiny_encoder(d_s=16)
        ema = EMATargetEncoder(enc, tau_base=0.9, tau_final=0.999, total_steps=100)
        tau_start = ema.tau
        for _ in range(50):
            ema.update(enc)
        tau_mid = ema.tau
        for _ in range(50):
            ema.update(enc)
        tau_end = ema.tau
        # Should ramp from ~0.9 to ~0.999
        assert tau_start < tau_mid < tau_end

    def test_stop_gradient(self):
        enc = _make_tiny_encoder(d_s=16)
        ema = EMATargetEncoder(enc)
        ids = torch.randint(0, 100, (2, 10))
        mask = torch.ones(2, 10, dtype=torch.long)
        out = ema.encode(ids, mask)
        assert not out.requires_grad


class TestLoss:
    def test_loss_is_non_negative(self):
        loss_fn = SocialJEPALoss(gamma=0.95, lambda_var=1.0, lambda_cov=0.04)
        preds = torch.randn(4, 5, 16)
        targets = torch.randn(4, 5, 16)
        online = torch.randn(4, 16)
        result = loss_fn(preds, targets, online)
        assert result["loss"].item() >= 0.0

    def test_loss_is_finite(self):
        loss_fn = SocialJEPALoss()
        preds = torch.randn(4, 5, 16)
        targets = torch.randn(4, 5, 16)
        online = torch.randn(4, 16)
        result = loss_fn(preds, targets, online)
        assert torch.isfinite(result["loss"])

    def test_jepa_zero_when_perfect(self):
        loss_fn = SocialJEPALoss(lambda_var=0.0, lambda_cov=0.0)
        x = torch.randn(4, 5, 16)
        result = loss_fn(x, x.clone(), x[:, 0])
        assert result["jepa"].item() < 1e-6

    def test_variance_term_zero_when_spread(self):
        loss_fn = SocialJEPALoss(eps_var=0.01)
        online = torch.randn(100, 16) * 5.0  # large spread
        var_loss = loss_fn._variance_loss(online)
        assert var_loss.item() < 1e-4

    def test_variance_term_nonzero_when_collapsed(self):
        loss_fn = SocialJEPALoss(eps_var=1.0)
        online = torch.ones(100, 16) * 0.5 + torch.randn(100, 16) * 0.001
        var_loss = loss_fn._variance_loss(online)
        assert var_loss.item() > 0.5

    def test_covariance_term_zero_for_uncorrelated(self):
        loss_fn = SocialJEPALoss()
        online = torch.randn(1000, 4)
        cov_loss = loss_fn._covariance_loss(online)
        assert cov_loss.item() < 0.1  # small for random data

    def test_discount_weights_decay(self):
        loss_fn = SocialJEPALoss(gamma=0.5, lambda_var=0.0, lambda_cov=0.0)
        preds = torch.zeros(4, 5, 16)
        targets = torch.ones(4, 5, 16)
        online = torch.randn(4, 16)
        result = loss_fn(preds, targets, online)

        loss_fn2 = SocialJEPALoss(gamma=1.0, lambda_var=0.0, lambda_cov=0.0)
        result2 = loss_fn2(preds, targets, online)
        assert result["loss"].item() < result2["loss"].item()


class TestSocialJEPA:
    def test_forward_shapes(self):
        model = _make_tiny_model(d_s=16)
        B, K = 3, 5
        L = 20
        input_ids = torch.randint(0, 100, (B, K + 1, L))
        attn_mask = torch.ones(B, K + 1, L, dtype=torch.long)
        actions = torch.randint(0, 8, (B, K))
        tg = torch.rand(B, K)
        s0, preds = model(input_ids, attn_mask, actions, tg)
        assert s0.shape == (B, 16)
        assert preds.shape == (B, K, 16)

    def test_training_step_loss_decreases(self):
        model = _make_tiny_model(d_s=16)
        ema = EMATargetEncoder(model.encoder, tau_base=0.99, total_steps=100)
        loss_fn = SocialJEPALoss(lambda_var=0.0, lambda_cov=0.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        B, K, L = 4, 3, 15
        input_ids = torch.randint(0, 100, (B, K + 1, L))
        attn_mask = torch.ones(B, K + 1, L, dtype=torch.long)
        actions = torch.randint(0, 8, (B, K))
        tg = torch.rand(B, K)

        losses = []
        for _ in range(10):
            model.train()
            s0, preds = model(input_ids, attn_mask, actions, tg)
            with torch.no_grad():
                targets = []
                for k in range(1, K + 1):
                    targets.append(ema.encode(input_ids[:, k], attn_mask[:, k]))
                targets = torch.stack(targets, dim=1)

            result = loss_fn(preds, targets, s0)
            optimizer.zero_grad()
            result["loss"].backward()
            optimizer.step()
            ema.update(model.encoder)
            losses.append(result["loss"].item())

        assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"


class TestCollate:
    def test_collate_pads_correctly(self):
        samples = [
            {
                "history_ids": [[1, 2, 3], [4, 5]],
                "actions": torch.tensor([0]),
                "time_gaps": torch.tensor([0.5]),
                "oracle_Z": torch.randn(2, 9),
            },
            {
                "history_ids": [[1, 2], [4, 5, 6, 7]],
                "actions": torch.tensor([1]),
                "time_gaps": torch.tensor([0.3]),
                "oracle_Z": torch.randn(2, 9),
            },
        ]
        batch = lid_collate_fn(samples)
        assert batch["input_ids"].shape == (2, 2, 4)  # max len = 4
        assert batch["attention_mask"].shape == (2, 2, 4)
        assert batch["actions"].shape == (2, 1)
        assert batch["oracle_Z"].shape == (2, 2, 9)

        # Verify padding: first sample, second step has len 2 -> 2 zeros
        assert batch["attention_mask"][0, 1, 2:].sum() == 0
