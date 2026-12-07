"""Tests for quality gate logic."""

from __future__ import annotations

import numpy as np
import pytest

from social_jepa.utils import (
    Domain,
    NUM_TRAITS,
    LATENT_DIM,
    load_config,
)
from social_jepa.dynamics import Trajectory, generate_episode
from social_jepa.policy import generate_episode_with_policy, CoverageTracker
from social_jepa.data import RenderedEpisode
from social_jepa.quality_gates import (
    check_action_leakage,
    check_coverage,
    check_dynamics_validity,
    check_lexical_overlap,
    check_template_isolation,
    check_shortcut_gate,
    check_signal_gate,
)


@pytest.fixture
def cfg():
    return load_config()


def _make_rendered_episode(
    traj: Trajectory,
    episode_id: str,
    split_id: str,
    template_family: int,
    ood_mechanism=None,
) -> RenderedEpisode:
    """Create a RenderedEpisode with placeholder text."""
    T = len(traj.actions)
    return RenderedEpisode(
        episode_id=episode_id,
        domain=traj.episode_config.domain,
        seed=traj.episode_config.seed,
        split_id=split_id,
        trajectory=traj,
        user_responses=[f"user response {t}" for t in range(T)],
        agent_utterances=[f"agent utterance {t}" for t in range(T)],
        template_family=template_family,
        ood_mechanism=ood_mechanism,
    )


class TestDynamicsValidity:
    def test_valid_trajectories_pass(self, cfg):
        episodes = []
        for i in range(5):
            traj = generate_episode(Domain(i % 5), seed=i, cfg=cfg)
            ep = _make_rendered_episode(traj, f"ep_{i}", "id_train", 1)
            episodes.append(ep)
        result = check_dynamics_validity(episodes, cfg)
        assert result.passed, f"Dynamics validity failed: {result.details}"
        assert result.measured < 1e-10

    def test_corrupted_trajectory_fails(self, cfg):
        traj = generate_episode(Domain.Tutoring, seed=0, cfg=cfg)
        traj.Z[10, NUM_TRAITS + 0] += 0.5  # corrupt trust at t=10
        ep = _make_rendered_episode(traj, "corrupt", "id_train", 1)
        result = check_dynamics_validity([ep], cfg)
        assert not result.passed


class TestTemplateIsolation:
    def test_no_overlap_passes(self, cfg):
        episodes = []
        for i in range(10):
            traj = generate_episode(Domain(i % 5), seed=i, cfg=cfg)
            fam = (i % 10) + 1 if i < 5 else (i % 6) + 11
            split = "id_train" if i < 5 else "id_test"
            ep = _make_rendered_episode(traj, f"ep_{i}", split, fam)
            episodes.append(ep)
        result = check_template_isolation(episodes)
        assert result.passed

    def test_overlap_fails(self, cfg):
        episodes = []
        for i in range(4):
            traj = generate_episode(Domain(i % 5), seed=i, cfg=cfg)
            split = "id_train" if i < 2 else "id_test"
            ep = _make_rendered_episode(traj, f"ep_{i}", split, template_family=5)
            episodes.append(ep)
        result = check_template_isolation(episodes)
        assert not result.passed


class TestCoverage:
    def test_sufficient_coverage_passes(self, cfg):
        """At 1000 episodes the behavior policy visits every in-support cell."""
        coverage = CoverageTracker()
        episodes = []
        for i in range(1000):
            traj = generate_episode_with_policy(Domain(i % 5), seed=i, cfg=cfg, coverage=coverage)
            ep = _make_rendered_episode(traj, f"ep_{i}", "id_train", 1)
            episodes.append(ep)
        result = check_coverage(episodes, cfg, n_min=1)
        assert result.passed, f"Coverage failed: {result.details}"

    def test_empty_fails(self, cfg):
        result = check_coverage([], cfg, n_min=1)
        assert not result.passed


class TestSignalGate:
    def test_placeholder_text_low_r2(self, cfg):
        """Placeholder text carries no state info; R^2 should be low."""
        train_texts = [f"user response {i}" for i in range(100)]
        val_texts = [f"user response {i}" for i in range(100, 150)]
        train_Z = np.random.RandomState(0).rand(100, LATENT_DIM)
        val_Z = np.random.RandomState(1).rand(50, LATENT_DIM)
        result = check_signal_gate(
            train_texts, train_Z, val_texts, val_Z,
            r_min=0.20,
        )
        assert result.measured < 0.20


class TestShortcutGate:
    def test_random_text_passes(self, cfg):
        """Random text should have near-zero R^2, passing the shortcut gate."""
        rng = np.random.RandomState(42)
        words = ["hello", "confused", "angry", "okay", "fine", "worried", "great", "bad"]
        train_texts = [" ".join(rng.choice(words, size=10)) for _ in range(100)]
        ood_texts = [" ".join(rng.choice(words, size=10)) for _ in range(50)]
        train_Z = rng.rand(100, LATENT_DIM)
        ood_Z = rng.rand(50, LATENT_DIM)
        result = check_shortcut_gate(
            train_texts, train_Z, ood_texts, ood_Z, r_max=0.20,
        )
        assert result.passed, f"Shortcut gate failed on random text: R^2={result.measured:.4f}"


class TestLexicalOverlap:
    def test_distinct_text_passes(self):
        """Totally different train vs eval text should have low Jaccard."""
        train_texts = [
            "The dog ran across the field quickly.",
            "She opened the window to let in fresh air.",
        ]
        eval_texts = [
            "Quantum computing leverages superposition and entanglement.",
            "Photosynthesis converts sunlight into chemical energy.",
        ]
        result = check_lexical_overlap(train_texts, eval_texts, delta=0.70)
        assert result.passed
        assert result.measured < 0.70

    def test_identical_text_fails(self):
        """Identical text should have Jaccard = 1.0, which exceeds delta."""
        texts = ["Hello world, this is a test sentence."] * 10
        result = check_lexical_overlap(texts, texts, delta=0.70)
        assert not result.passed
        assert result.measured > 0.99


class TestActionLeakage:
    def test_random_actions_passes(self):
        """Random text + random actions should give near-chance accuracy."""
        rng = np.random.RandomState(42)
        words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta",
                 "theta", "iota", "kappa", "lambda"]
        texts = [" ".join(rng.choice(words, size=8)) for _ in range(200)]
        actions = rng.randint(0, 8, size=200)
        result = check_action_leakage(texts, actions, threshold=0.30)
        assert result.passed

    def test_leaking_text_fails(self):
        """Text that encodes the action name should be easily predictable."""
        from social_jepa.utils import ACTION_NAMES
        rng = np.random.RandomState(0)
        texts = []
        actions = []
        for _ in range(200):
            a = rng.randint(0, 8)
            actions.append(a)
            texts.append(f"The action taken was {ACTION_NAMES[a]} and it worked.")
        result = check_action_leakage(texts, np.array(actions), threshold=0.30)
        assert not result.passed
