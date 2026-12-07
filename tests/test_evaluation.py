"""Tests for the evaluation module (evaluation.py) and baselines (baselines.py)."""

import numpy as np
import pytest

from social_jepa.evaluation import compute_collapse_diagnostics
from social_jepa.baselines import (
    ActionOnlyBaseline,
    GenWMBaseline,
    MeanReversionPredictor,
    OracleEncoderDynamics,
    TFIDFProbeBaseline,
)
from social_jepa.utils import LATENT_DIM, NUM_DYNAMIC, NUM_TRAITS, DYNAMIC_NAMES, load_config


class TestCollapseDiagnostics:
    def test_high_variance_for_spread(self):
        embeddings = np.random.randn(200, 32) * 5.0
        diag = compute_collapse_diagnostics(embeddings)
        assert diag.per_dim_variance.mean() > 10.0
        assert diag.effective_rank > 20

    def test_low_variance_for_collapsed(self):
        # True collapse: all points map to approximately the same vector,
        # with variation only along one direction.
        rng = np.random.RandomState(42)
        base = rng.randn(1, 32) * 0.001
        noise = rng.randn(200, 1) * 1.0
        direction = rng.randn(1, 32)
        direction /= np.linalg.norm(direction)
        embeddings = base + noise @ direction  # rank-1 variation
        diag = compute_collapse_diagnostics(embeddings)
        assert diag.effective_rank < 3

    def test_off_diag_cov_for_identity(self):
        embeddings = np.random.randn(500, 16)
        diag = compute_collapse_diagnostics(embeddings)
        assert diag.off_diag_cov_energy < 0.5

    def test_singular_values_shape(self):
        N, d = 100, 20
        embeddings = np.random.randn(N, d)
        diag = compute_collapse_diagnostics(embeddings)
        assert len(diag.singular_values) == min(N, d)


class TestMeanReversionPredictor:
    def test_predict_converges_to_equilibrium(self):
        cfg = load_config()
        pred = MeanReversionPredictor(cfg)

        Z_t = np.zeros(LATENT_DIM)
        Z_t[:NUM_TRAITS] = 0.5
        Z_t[NUM_TRAITS:] = np.array([0.9, 0.1, 0.8, 0.1, 0.7, 0.1])

        # The slowest rate is lambda = 0.02 (trust, resistance; half-life ~35
        # steps), so k=200 is about 6 half-lives.
        result = pred.predict(Z_t, "Tutoring", k=200)
        eq = cfg.domain_equilibria["Tutoring"]
        expected = np.array([eq[d] for d in DYNAMIC_NAMES])
        np.testing.assert_allclose(result, expected, atol=0.02)

    def test_k0_returns_current(self):
        cfg = load_config()
        pred = MeanReversionPredictor(cfg)
        Z_t = np.random.rand(LATENT_DIM)
        result = pred.predict(Z_t, "Tutoring", k=0)
        np.testing.assert_allclose(result, Z_t[NUM_TRAITS:])


class TestOracleEncoderDynamics:
    def test_fit_predict_shape(self):
        N = 100
        Z_t = np.random.rand(N, LATENT_DIM)
        Z_tp1 = np.random.rand(N, LATENT_DIM)
        actions = np.random.randint(0, 8, N)
        time_gaps = np.random.rand(N) * 5.0

        model = OracleEncoderDynamics(hidden=(32,), max_iter=10)
        model.fit(Z_t, Z_tp1, actions, time_gaps)
        preds = model.predict(Z_t, actions, time_gaps)
        assert preds.shape == (N, NUM_DYNAMIC)


class TestTFIDFBaseline:
    def test_fit_predict(self):
        texts = ["hello world trust", "angry frustrated"] * 50
        Z = np.random.rand(100, LATENT_DIM)
        model = TFIDFProbeBaseline(max_features=50)
        model.fit(texts, Z)
        preds = model.predict(texts[:10])
        assert preds.shape == (10, NUM_DYNAMIC)


class TestActionOnlyBaseline:
    def test_fit_predict_shape(self):
        N = 200
        actions = np.random.randint(0, 8, N)
        time_gaps = np.random.rand(N) * 5.0
        Z = np.random.rand(N, LATENT_DIM)

        model = ActionOnlyBaseline(hidden=(16,), max_iter=10)
        model.fit(actions, time_gaps, Z)
        preds = model.predict(actions[:20], time_gaps[:20])
        assert preds.shape == (20, NUM_DYNAMIC)


class TestGenWMTrainingExample:
    def test_max_length_is_history_window_plus_target(self):
        model = GenWMBaseline(k_init=128, k_recent=384, max_target_tokens=256)
        assert model.max_length == 768

    def test_full_history_window_keeps_whole_target(self):
        model = GenWMBaseline()
        history = list(range(1000, 3000))
        target = list(range(1, 204))
        ids, mask, labels = model._build_training_example(history, target, pad_id=0)

        assert len(ids) == len(mask) == len(labels) == model.max_length
        window = model.k_init + model.k_recent
        assert ids[:window] == history[:model.k_init] + history[-model.k_recent:]
        assert [x for x in labels if x != -100] == target
        assert labels[window:window + len(target)] == target
        assert sum(mask) == window + len(target)

    def test_short_history_is_padded_after_target(self):
        model = GenWMBaseline()
        ids, mask, labels = model._build_training_example([5, 6, 7], [8, 9], pad_id=0)
        assert ids[:5] == [5, 6, 7, 8, 9] and set(ids[5:]) == {0}
        assert labels[:5] == [-100, -100, -100, 8, 9] and set(labels[5:]) == {-100}
        assert sum(mask) == 5

    def test_target_over_budget_raises(self):
        model = GenWMBaseline(max_target_tokens=4)
        with pytest.raises(ValueError, match="max_target_tokens"):
            model._build_training_example([1, 2, 3], [1, 2, 3, 4, 5], pad_id=0)

    def test_paper_setting_cuts_the_sequence_at_paper_max_length(self):
        model = GenWMBaseline(paper_max_length=512)
        assert model.max_length == 512

        # A full history window leaves no room: the whole target is cut
        history = list(range(1000, 3000))
        ids, mask, labels = model._build_training_example(history, [7, 8, 9], pad_id=0)
        assert ids == history[:model.k_init] + history[-model.k_recent:]
        assert set(labels) == {-100} and sum(mask) == 512

        # A shorter history keeps the part of the target that fits
        history = list(range(1000, 1510))
        ids, mask, labels = model._build_training_example(history, [7, 8, 9], pad_id=0)
        assert ids == history + [7, 8]
        assert labels == [-100] * 510 + [7, 8]
