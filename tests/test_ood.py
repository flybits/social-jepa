"""Unit tests for OOD shift mechanisms."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from social_jepa.utils import (
    Domain,
    DYNAMIC_NAMES,
    LIDConfig,
    DYN_AROUSAL,
    DYN_RESIST,
    NUM_DYNAMIC,
    NUM_TRAITS,
    load_config,
    make_rng,
)
from social_jepa.dynamics import (
    backfire_gate,
    generate_episode,
    make_episode_config,
)
from social_jepa.ood import (
    apply_shift_noise,
    apply_shift_rare,
    apply_shift_threshold,
    generate_episode_shift_delay,
    generate_episode_shift_family,
)


@pytest.fixture
def cfg() -> LIDConfig:
    return load_config()


class TestShiftThreshold:
    def test_lower_bias_increases_backfire(self, cfg):
        """Lowering b_bf from 3.5 to 2.0 should substantially increase backfire rate."""
        cfg_shifted = apply_shift_threshold(cfg, b_bf=2.0)
        assert cfg_shifted.b_bf == 2.0
        assert cfg.b_bf == 3.5  # original unchanged

        total, bf_count_id, bf_count_ood = 0, 0, 0
        for seed in range(100):
            domain = Domain(seed % 5)
            traj_id = generate_episode(domain, seed, cfg)
            traj_ood = generate_episode(domain, seed, cfg_shifted)
            for t in range(cfg.num_turns):
                ar_id = traj_id.Z[t, NUM_TRAITS + DYN_AROUSAL]
                res_id = traj_id.Z[t, NUM_TRAITS + DYN_RESIST]
                if backfire_gate(ar_id, res_id, cfg.w_ga, cfg.w_gr, cfg.b_bf) > 0.5:
                    bf_count_id += 1

                ar_ood = traj_ood.Z[t, NUM_TRAITS + DYN_AROUSAL]
                res_ood = traj_ood.Z[t, NUM_TRAITS + DYN_RESIST]
                if backfire_gate(ar_ood, res_ood, cfg_shifted.w_ga, cfg_shifted.w_gr, cfg_shifted.b_bf) > 0.5:
                    bf_count_ood += 1
                total += 1

        rate_id = bf_count_id / total
        rate_ood = bf_count_ood / total
        assert rate_ood > rate_id, (
            f"Threshold shift should increase backfire: ID={rate_id:.3f}, OOD={rate_ood:.3f}"
        )
        assert rate_ood > 0.30, f"Expected substantial backfire increase, got {rate_ood:.3f}"


class TestShiftDelay:
    def test_delay_produces_different_trajectories(self, cfg):
        """Delayed dynamics should differ from ID (same seed, same actions)."""
        seed = 42
        domain = Domain.Tutoring
        traj_id = generate_episode(domain, seed, cfg)

        traj_delay = generate_episode_shift_delay(
            domain, seed, cfg, rho_delay=0.4,
            action_sequence=traj_id.actions,
            time_gap_sequence=traj_id.time_gaps,
        )

        # The delay kernel spreads each step's drift over later steps.
        diff = np.abs(traj_id.Z - traj_delay.Z).mean()
        assert diff > 0.001, f"Delay shift should produce different trajectories, mean diff={diff}"

    def test_delay_shapes(self, cfg):
        traj = generate_episode_shift_delay(Domain.MedTriage, 77, cfg, rho_delay=0.6)
        T = cfg.num_turns
        assert traj.Z.shape == (T + 1, NUM_TRAITS + NUM_DYNAMIC)

    def test_delay_values_in_range(self, cfg):
        traj = generate_episode_shift_delay(Domain.Persuasion, 99, cfg, rho_delay=0.4)
        assert np.all(traj.Z[:, NUM_TRAITS:] >= 0.0)
        assert np.all(traj.Z[:, NUM_TRAITS:] <= 1.0)


class TestShiftNoise:
    def test_word_dropout(self):
        rng = make_rng(42)
        text = "I am feeling very confused about this whole situation and need help"
        modified = apply_shift_noise(text, rng, word_dropout_rate=0.5)
        assert "[...]" in modified, "Word dropout should insert [...] markers"
        assert len(modified) > 0

    def test_no_dropout_at_zero_rate(self):
        rng = make_rng(42)
        text = "The quick brown fox"
        modified = apply_shift_noise(text, rng, word_dropout_rate=0.0, max_fillers=0)
        assert "[...]" not in modified


class TestShiftRare:
    def test_higher_initial_arousal_resistance(self, cfg):
        """Shift-Rare should produce higher initial arousal and resistance."""
        cfg_rare = apply_shift_rare(cfg)

        n = 500
        ar_id = np.zeros(n)
        ar_rare = np.zeros(n)
        res_id = np.zeros(n)
        res_rare = np.zeros(n)

        for i in range(n):
            rng_id = make_rng(i)
            ep_id = make_episode_config(Domain(i % 5), i, cfg, rng_id)

            rng_rare = make_rng(i)
            ep_rare = make_episode_config(Domain(i % 5), i, cfg_rare, rng_rare)

            ar_id[i] = ep_id.initial_dynamic[DYN_AROUSAL]
            ar_rare[i] = ep_rare.initial_dynamic[DYN_AROUSAL]
            res_id[i] = ep_id.initial_dynamic[DYN_RESIST]
            res_rare[i] = ep_rare.initial_dynamic[DYN_RESIST]

        assert ar_rare.mean() > ar_id.mean() + 0.05, (
            f"Rare arousal mean {ar_rare.mean():.3f} should be higher than ID {ar_id.mean():.3f}"
        )
        assert res_rare.mean() > res_id.mean() + 0.05, (
            f"Rare resistance mean {res_rare.mean():.3f} should be higher than ID {res_id.mean():.3f}"
        )

    def test_rare_increases_backfire_rate(self, cfg):
        """Shift-Rare should substantially elevate backfire rate above ID default.

        With uniform-random actions (generate_episode), mean reversion pulls
        coordinates back, so the test checks that the rate exceeds 1.3x the
        ID rate and 0.20.
        """
        cfg_rare = apply_shift_rare(cfg)

        def _measure_rate(c):
            total, bf = 0, 0
            for seed in range(200):
                traj = generate_episode(Domain(seed % 5), seed, c)
                for t in range(c.num_turns):
                    ar = traj.Z[t, NUM_TRAITS + DYN_AROUSAL]
                    res = traj.Z[t, NUM_TRAITS + DYN_RESIST]
                    if backfire_gate(ar, res) > 0.5:
                        bf += 1
                    total += 1
            return bf / total

        rate_id = _measure_rate(cfg)
        rate_rare = _measure_rate(cfg_rare)

        assert rate_rare > rate_id * 1.3, (
            f"Shift-Rare rate {rate_rare:.3f} should be substantially above ID {rate_id:.3f}"
        )
        assert rate_rare > 0.20, (
            f"Shift-Rare backfire rate {rate_rare:.3f} should be above 0.20"
        )


class TestShiftFamily:
    def test_family_produces_different_trajectories(self, cfg):
        """Alternative dynamics should differ from ID."""
        seed = 42
        domain = Domain.Tutoring
        traj_id = generate_episode(domain, seed, cfg)
        traj_fam = generate_episode_shift_family(
            domain, seed, cfg,
            action_sequence=traj_id.actions,
            time_gap_sequence=traj_id.time_gaps,
        )

        diff = np.abs(traj_id.Z - traj_fam.Z).mean()
        assert diff > 0.001, f"Family shift should produce different trajectories, mean diff={diff}"

    def test_family_values_in_range(self, cfg):
        for seed in range(50):
            domain = Domain(seed % 5)
            traj = generate_episode_shift_family(domain, seed, cfg)
            assert np.all(traj.Z[:, NUM_TRAITS:] >= 0.0), f"Negative values in family ep {seed}"
            assert np.all(traj.Z[:, NUM_TRAITS:] <= 1.0), f"Values > 1 in family ep {seed}"

    def test_family_shapes(self, cfg):
        traj = generate_episode_shift_family(Domain.CustomerService, 55, cfg)
        T = cfg.num_turns
        assert traj.Z.shape == (T + 1, NUM_TRAITS + NUM_DYNAMIC)

    def test_family_marginal_distribution_matching(self, cfg):
        """Shift-Family marginals should approximately match ID marginals.

        The Shift-Family scale constants are calibrated so the marginal
        distributions of Z_t stay close to the ID dynamics. The test checks
        at t=25 (the final state of a 25-turn episode) that per-coordinate
        KS < 0.15 and per-coordinate mean difference < 0.05.
        """
        n_episodes = 500
        t_sample = 25

        id_states = np.zeros((n_episodes, NUM_DYNAMIC))
        fam_states = np.zeros((n_episodes, NUM_DYNAMIC))

        for i in range(n_episodes):
            domain = Domain(i % 5)
            traj_id = generate_episode(domain, seed=i, cfg=cfg)
            traj_fam = generate_episode_shift_family(domain, seed=i + 10000, cfg=cfg)
            id_states[i] = traj_id.Z[t_sample, NUM_TRAITS:]
            fam_states[i] = traj_fam.Z[t_sample, NUM_TRAITS:]

        for j, name in enumerate(DYNAMIC_NAMES):
            ks_stat, _ = stats.ks_2samp(id_states[:, j], fam_states[:, j])
            mean_diff = abs(id_states[:, j].mean() - fam_states[:, j].mean())
            assert ks_stat < 0.15, (
                f"Shift-Family marginal for {name} too far from ID: "
                f"KS={ks_stat:.4f} (need < 0.15)"
            )
            assert mean_diff < 0.05, (
                f"Shift-Family mean for {name} too far from ID: "
                f"diff={mean_diff:.4f} (need < 0.05)"
            )
