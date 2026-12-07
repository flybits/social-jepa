"""Unit tests for the behavior policy and coverage tracking."""

from __future__ import annotations

import numpy as np
import pytest

from social_jepa.utils import (
    Action,
    Domain,
    LIDConfig,
    NUM_ACTIONS,
    load_config,
    make_rng,
)
from social_jepa.dynamics import make_episode_config
from social_jepa.policy import (
    CoverageTracker,
    TOTAL_CELLS,
    cell_index,
    compute_latent_bin,
    compute_time_gap_bin,
    generate_episode_with_policy,
    pi_explore,
    pi_mixture,
    pi_struct,
)


@pytest.fixture
def cfg() -> LIDConfig:
    return load_config()


class TestRegimeBinning:
    def test_low_arousal_low_resist(self, cfg):
        dynamic = np.array([0.5, 0.1, 0.1, 0.3, 0.3, 0.2])
        b = compute_latent_bin(dynamic, cfg)
        assert 0 <= b <= 8, f"Expected grid bin, got {b}"
        assert b == 0  # ar_bin=0 (low) * 3 + res_bin=0 (low) = 0

    def test_high_arousal_high_resist(self, cfg):
        dynamic = np.array([0.5, 0.8, 0.8, 0.3, 0.3, 0.2])
        b = compute_latent_bin(dynamic, cfg)
        assert 0 <= b <= 8
        assert b == 8  # ar_bin=2 * 3 + res_bin=2 = 8

    def test_boundary_bin(self, cfg):
        """ar=0.5, res=0.5 -> gate_val = 3*0.5+4*0.5-3.5 = 0 -> within boundary."""
        dynamic = np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.2])
        b = compute_latent_bin(dynamic, cfg)
        assert 9 <= b <= 11, f"Expected boundary bin, got {b}"

    def test_time_gap_bins(self, cfg):
        assert compute_time_gap_bin(0.5, cfg) == 0   # short < 1.0
        assert compute_time_gap_bin(3.0, cfg) == 1   # medium [1.0, 5.0)
        assert compute_time_gap_bin(10.0, cfg) == 2   # long >= 5.0


class TestPolicyOutputs:
    def test_pi_struct_sums_to_one(self, cfg):
        rng = make_rng(42)
        ep = make_episode_config(Domain.Tutoring, 42, cfg, rng)
        dynamic = ep.initial_dynamic.copy()
        probs = pi_struct(dynamic, ep.traits, ep, cfg)
        assert abs(probs.sum() - 1.0) < 1e-10
        assert np.all(probs >= 0)

    def test_pi_explore_sums_to_one(self, cfg):
        dynamic = np.array([0.5, 0.3, 0.3, 0.3, 0.3, 0.3])
        probs = pi_explore(dynamic, 1.0, cfg)
        assert abs(probs.sum() - 1.0) < 1e-10
        assert np.all(probs >= 0)

    def test_pi_mixture_sums_to_one(self, cfg):
        rng = make_rng(42)
        ep = make_episode_config(Domain.Tutoring, 42, cfg, rng)
        dynamic = ep.initial_dynamic.copy()
        probs = pi_mixture(dynamic, ep.traits, 1.0, ep, cfg)
        assert abs(probs.sum() - 1.0) < 1e-10
        assert np.all(probs >= 0)

    def test_exploration_upweights_deficit_cells(self, cfg):
        """When coverage tracker has empty cells, pi_explore should
        up-weight corresponding actions."""
        coverage = CoverageTracker()
        dynamic = np.array([0.5, 0.1, 0.1, 0.3, 0.3, 0.2])
        # Give every action a high count at this (latent bin, time-gap bin)
        from social_jepa.policy import compute_latent_bin, compute_time_gap_bin
        lb = compute_latent_bin(dynamic, cfg)
        tb = compute_time_gap_bin(1.0, cfg)
        for a in range(NUM_ACTIONS):
            coverage.counts[cell_index(a, lb, tb)] = 100
        # Empty out one action
        coverage.counts[cell_index(Action.Boundary, lb, tb)] = 0

        probs = pi_explore(dynamic, 1.0, cfg, coverage)
        assert probs[Action.Boundary] > probs[Action.Clarify], (
            "Boundary should be upweighted when its cell is empty"
        )


class TestActionFrequency:
    def test_no_extreme_action_frequencies(self, cfg):
        """Over 550 episodes, no action < 5% or pair > 50%."""
        action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)
        coverage = CoverageTracker()

        for seed in range(550):
            domain = Domain(seed % 5)
            traj = generate_episode_with_policy(domain, seed, cfg, coverage)
            for a in traj.actions:
                action_counts[a] += 1

        total = action_counts.sum()
        freqs = action_counts / total

        for a in Action:
            assert freqs[a] >= 0.05, (
                f"Action {a.name} frequency {freqs[a]:.3f} < 5%"
            )

        for i in range(NUM_ACTIONS):
            for j in range(i + 1, NUM_ACTIONS):
                pair_freq = (action_counts[i] + action_counts[j]) / total
                assert pair_freq <= 0.50, (
                    f"Actions {Action(i).name}+{Action(j).name} "
                    f"frequency {pair_freq:.3f} > 50%"
                )


class TestCoverage:
    def test_550_episode_coverage(self, cfg):
        """550 episodes should cover the vast majority of the 288 cells.

        Checks that the behavior policy π_b visits >= 97% of cells at least
        once and >= 90% of cells at least n_min times.
        """
        coverage = CoverageTracker()

        for seed in range(550):
            domain = Domain(seed % 5)
            generate_episode_with_policy(domain, seed, cfg, coverage)

        filled = int((coverage.counts >= 1).sum())
        filled_at_n_min = int((coverage.counts >= cfg.n_min).sum())
        fill_rate = filled / TOTAL_CELLS
        fill_rate_nmin = filled_at_n_min / TOTAL_CELLS

        assert fill_rate >= 0.97, (
            f"Only {filled}/{TOTAL_CELLS} cells have any visits "
            f"({fill_rate:.1%}). Expected >= 97%."
        )
        assert fill_rate_nmin >= 0.90, (
            f"Only {filled_at_n_min}/{TOTAL_CELLS} cells have >= {cfg.n_min} visits "
            f"({fill_rate_nmin:.1%}). Expected >= 90%."
        )

    def test_exploration_provides_broad_coverage(self, cfg):
        """Over 550 episodes, the mixture policy π_b should visit >= 98% of cells."""
        coverage_policy = CoverageTracker()
        for seed in range(550):
            domain = Domain(seed % 5)
            generate_episode_with_policy(domain, seed, cfg, coverage_policy)

        filled = int((coverage_policy.counts >= 1).sum())
        fill_rate = filled / TOTAL_CELLS

        assert fill_rate >= 0.98, (
            f"Policy coverage {filled}/{TOTAL_CELLS} ({fill_rate:.1%}) should be >= 98%"
        )
