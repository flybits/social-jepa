"""Unit tests for the dynamics engine."""

from __future__ import annotations

import numpy as np
import pytest

from social_jepa.utils import (
    Action,
    Domain,
    LIDConfig,
    DYNAMIC_NAMES,
    DYN_AROUSAL,
    DYN_RESIST,
    DYN_TRUST,
    NUM_DYNAMIC,
    NUM_TRAITS,
    load_config,
    make_rng,
)
from social_jepa.dynamics import (
    backfire_gate,
    compute_drift,
    generate_episode,
    make_episode_config,
    step,
)


@pytest.fixture
def cfg() -> LIDConfig:
    return load_config()


class TestBackfireGate:
    def test_low_arousal_low_resist(self):
        """Calm state -> gate near 0."""
        g = backfire_gate(0.1, 0.1)
        assert g < 0.1, f"Expected gate < 0.1 in calm state, got {g}"

    def test_high_arousal_high_resist(self):
        """Agitated state -> gate near 1."""
        g = backfire_gate(0.9, 0.9)
        assert g > 0.9, f"Expected gate > 0.9 in agitated state, got {g}"

    def test_boundary(self):
        """At the decision boundary, gate should be ~0.5."""
        # w_ga * ar + w_gr * res = b_bf => 3*ar + 4*res = 3.5
        # e.g., ar=0.5, res=0.5 => 3*0.5 + 4*0.5 = 3.5 => gate = 0.5
        g = backfire_gate(0.5, 0.5)
        assert abs(g - 0.5) < 0.01, f"Expected gate ~0.5 at boundary, got {g}"

    def test_custom_params(self):
        g = backfire_gate(0.5, 0.5, w_ga=0.0, w_gr=0.0, b_bf=0.0)
        assert abs(g - 0.5) < 0.01


class TestDeterministicRollout:
    """Zero-noise, jitter-free drift and rollout checks in the cooperative,
    backfire and boundary regimes, plus reproducibility and 5-step trust
    monotonicity."""

    def _make_ep(self, cfg, domain, traits, init_dynamic, seed=42):
        """Build an episode config with specific traits/initial state and no jitter."""
        rng = make_rng(seed)
        ep = make_episode_config(domain, seed, cfg, rng)
        ep.traits = traits.copy()
        ep.initial_dynamic = init_dynamic.copy()
        # Undo the jitter: use the config's base coefficients.
        from social_jepa.dynamics import _build_action_coeff_matrix, _build_secondary_vector
        ep.action_coeff_jittered = _build_action_coeff_matrix(cfg)
        ep.kappa_tr_jittered = _build_secondary_vector(cfg.kappa_tr)
        ep.beta_res_jittered = _build_secondary_vector(cfg.beta_res)
        ep.coupling_jittered = {
            "c_open": cfg.c_open,
            "stress_to_resist": cfg.stress_to_resist,
            "confusion_to_arousal": cfg.confusion_to_arousal,
            "confusion_to_load": cfg.confusion_to_load,
            "patience_trust_to_load": cfg.patience_trust_to_load,
            "expertise_trust_to_confusion": cfg.expertise_trust_to_confusion,
            "load_noexp_to_confusion": cfg.load_noexp_to_confusion,
            "resist_arousal_to_stress": cfg.resist_arousal_to_stress,
            "trust_to_stress": cfg.trust_to_stress,
        }
        return ep

    def test_cooperative_regime(self, cfg):
        """Low arousal, low resistance -> gamma_bf near 0. Validate should increase trust."""
        traits = np.array([0.5, 0.5, 0.5])
        init_dyn = np.array([0.5, 0.2, 0.2, 0.3, 0.3, 0.2])  # trust=0.5, low res/ar
        ep = self._make_ep(cfg, Domain.Tutoring, traits, init_dyn)

        g = backfire_gate(init_dyn[DYN_AROUSAL], init_dyn[DYN_RESIST])
        assert g < 0.2, f"Should be cooperative regime, gamma_bf={g}"

        drift = compute_drift(init_dyn, traits, Action.Validate, ep, cfg)

        # Trust should increase (positive alpha_tr for Validate + low backfire)
        assert drift[DYN_TRUST] > 0, f"Trust drift should be positive, got {drift[DYN_TRUST]}"
        # Resistance should decrease (negative alpha_res for Validate)
        assert drift[DYN_RESIST] < 0, f"Resistance drift should be negative, got {drift[DYN_RESIST]}"

        dynamic = init_dyn.copy()
        for _ in range(5):
            dynamic, _ = step(dynamic, traits, Action.Validate, 1.0, ep, cfg, noise=np.zeros(6))

        assert dynamic[DYN_TRUST] > init_dyn[DYN_TRUST], "Trust should have increased over 5 steps"
        assert dynamic[DYN_RESIST] < init_dyn[DYN_RESIST], "Resistance should have decreased"

    def test_backfire_regime(self, cfg):
        """High arousal, high resistance -> gamma_bf near 1. Actions should backfire."""
        traits = np.array([0.3, 0.5, 0.5])  # low openness damps the backfire penalty less
        init_dyn = np.array([0.4, 0.8, 0.8, 0.3, 0.3, 0.4])  # high res, high arousal

        ep = self._make_ep(cfg, Domain.Persuasion, traits, init_dyn)

        g = backfire_gate(init_dyn[DYN_AROUSAL], init_dyn[DYN_RESIST])
        assert g > 0.8, f"Should be backfire regime, gamma_bf={g}"

        # Correct has a large backfire penalty kappa_tr, so trust should fall.
        drift = compute_drift(init_dyn, traits, Action.Correct, ep, cfg)
        assert drift[DYN_TRUST] < 0, f"Trust should decrease in backfire, got {drift[DYN_TRUST]}"

    def test_boundary_regime(self, cfg):
        """Near the decision boundary, gamma_bf ~ 0.5."""
        traits = np.array([0.5, 0.5, 0.5])
        # ar=0.5, res=0.5 -> 3*0.5 + 4*0.5 = 3.5 = b_bf -> gate=0.5
        init_dyn = np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.3])

        ep = self._make_ep(cfg, Domain.CustomerService, traits, init_dyn)

        g = backfire_gate(init_dyn[DYN_AROUSAL], init_dyn[DYN_RESIST])
        assert 0.4 < g < 0.6, f"Should be boundary regime, gamma_bf={g}"

        # With gamma_bf ~ 0.5 the action term and the backfire penalty are both
        # half-weighted, so the net trust drift is small in either direction.
        drift = compute_drift(init_dyn, traits, Action.Validate, ep, cfg)
        assert abs(drift[DYN_TRUST]) < 0.15, "Trust drift should be modest at boundary"

    def test_zero_noise_reproducibility(self, cfg):
        """Same inputs -> same outputs with zero noise."""
        traits = np.array([0.5, 0.5, 0.5])
        init_dyn = np.array([0.5, 0.3, 0.3, 0.3, 0.3, 0.3])
        ep = self._make_ep(cfg, Domain.Tutoring, traits, init_dyn)

        zero_noise = np.zeros(NUM_DYNAMIC)
        d1, _ = step(init_dyn, traits, Action.Clarify, 1.0, ep, cfg, noise=zero_noise)
        d2, _ = step(init_dyn, traits, Action.Clarify, 1.0, ep, cfg, noise=zero_noise)
        np.testing.assert_array_equal(d1, d2)

    def test_five_step_trajectory(self, cfg):
        """Run 5 deterministic steps and verify monotonic trust increase with Validate
        in cooperative regime."""
        traits = np.array([0.5, 0.5, 0.5])
        init_dyn = np.array([0.5, 0.15, 0.15, 0.3, 0.3, 0.2])
        ep = self._make_ep(cfg, Domain.CareerMentoring, traits, init_dyn)

        dynamic = init_dyn.copy()
        trust_values = [dynamic[DYN_TRUST]]
        for _ in range(5):
            dynamic, _ = step(dynamic, traits, Action.Validate, 1.0, ep, cfg, noise=np.zeros(6))
            trust_values.append(dynamic[DYN_TRUST])

        for i in range(1, len(trust_values)):
            assert trust_values[i] >= trust_values[i - 1] - 1e-10, (
                f"Trust decreased at step {i}: {trust_values}"
            )


class TestClipping:
    def test_extreme_high(self, cfg):
        """A state near 1.0 stepped with Boundary, which raises most coordinates."""
        traits = np.array([0.5, 0.5, 0.5])
        init_dyn = np.array([0.99, 0.99, 0.99, 0.99, 0.99, 0.99])
        rng = make_rng(123)
        ep = make_episode_config(Domain.Tutoring, 123, cfg, rng)
        ep.traits = traits.copy()
        ep.initial_dynamic = init_dyn.copy()

        dynamic = init_dyn.copy()
        for _ in range(10):
            dynamic, _ = step(dynamic, traits, Action.Boundary, 5.0, ep, cfg, noise=np.zeros(6))
            assert np.all(dynamic >= 0.0) and np.all(dynamic <= 1.0), (
                f"Out of bounds: {dynamic}"
            )

    def test_extreme_low(self, cfg):
        """A state near 0.0 stepped with Validate, which lowers most coordinates."""
        traits = np.array([0.5, 0.5, 0.5])
        init_dyn = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
        rng = make_rng(456)
        ep = make_episode_config(Domain.Tutoring, 456, cfg, rng)
        ep.traits = traits.copy()
        ep.initial_dynamic = init_dyn.copy()

        dynamic = init_dyn.copy()
        for _ in range(10):
            dynamic, _ = step(dynamic, traits, Action.Validate, 5.0, ep, cfg, noise=np.zeros(6))
            assert np.all(dynamic >= 0.0) and np.all(dynamic <= 1.0), (
                f"Out of bounds: {dynamic}"
            )


class TestTraitStationarity:
    def test_traits_constant_within_episode(self, cfg):
        """Traits must not change within any episode."""
        for seed in range(100):
            domain = Domain(seed % 5)
            traj = generate_episode(domain, seed, cfg)
            traits_0 = traj.Z[0, :NUM_TRAITS]
            for t in range(1, cfg.num_turns + 1):
                np.testing.assert_array_equal(
                    traj.Z[t, :NUM_TRAITS], traits_0,
                    err_msg=f"Traits changed at step {t} in episode {seed}",
                )


class TestMeanReversion:
    def test_convergence_to_equilibrium(self, cfg):
        """With zero action effects and zero noise, coordinates should converge
        to domain-specific equilibria exponentially."""
        for domain in Domain:
            from social_jepa.dynamics import get_equilibria
            eq = get_equilibria(cfg, domain)

            traits = np.array([0.5, 0.5, 0.5])
            # Start away from equilibrium
            init_dyn = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.8])

            rng = make_rng(999)
            ep = make_episode_config(domain, 999, cfg, rng)
            ep.traits = traits.copy()
            ep.initial_dynamic = init_dyn.copy()
            # Zero action and coupling terms, so only mean reversion drives the state.
            ep.action_coeff_jittered = np.zeros_like(ep.action_coeff_jittered)
            ep.kappa_tr_jittered = np.zeros_like(ep.kappa_tr_jittered)
            ep.beta_res_jittered = np.zeros_like(ep.beta_res_jittered)
            for key in ep.coupling_jittered:
                ep.coupling_jittered[key] = 0.0

            dynamic = init_dyn.copy()
            for _ in range(200):
                dynamic, _ = step(
                    dynamic, traits, Action.Wait, 1.0, ep, cfg, noise=np.zeros(6),
                )

            for j, name in enumerate(DYNAMIC_NAMES):
                assert abs(dynamic[j] - eq[j]) < 0.05, (
                    f"{domain.name} {name}: expected ~{eq[j]}, got {dynamic[j]}"
                )


class TestBackfireFrequency:
    def test_id_backfire_rate(self, cfg):
        """Under ID defaults with uniform-random actions, backfire (gamma_bf > 0.5)
        should occur in 10-25% of timesteps."""
        total_steps = 0
        backfire_steps = 0
        for seed in range(500):
            domain = Domain(seed % 5)
            traj = generate_episode(domain, seed, cfg)
            for t in range(cfg.num_turns):
                ar = traj.Z[t, NUM_TRAITS + DYN_AROUSAL]
                res = traj.Z[t, NUM_TRAITS + DYN_RESIST]
                g = backfire_gate(ar, res, cfg.w_ga, cfg.w_gr, cfg.b_bf)
                total_steps += 1
                if g > 0.5:
                    backfire_steps += 1

        rate = backfire_steps / total_steps
        assert 0.10 <= rate <= 0.25, (
            f"Backfire rate {rate:.3f} outside expected range [0.10, 0.25]"
        )


class TestDistributions:
    def test_marginal_statistics_at_mid_episode(self, cfg):
        """Generate 1000 episodes and check that the marginal distributions at
        t=25 (the final state of a 25-turn episode) have reasonable mean and
        variance."""
        n_episodes = 1000
        t_check = 25
        all_dynamic = np.zeros((n_episodes, NUM_DYNAMIC))

        for seed in range(n_episodes):
            domain = Domain(seed % 5)
            traj = generate_episode(domain, seed, cfg)
            all_dynamic[seed] = traj.Z[t_check, NUM_TRAITS:]

        for j, name in enumerate(DYNAMIC_NAMES):
            mean_val = all_dynamic[:, j].mean()
            var_val = all_dynamic[:, j].var()
            assert 0.05 < mean_val < 0.95, (
                f"{name} mean at t={t_check}: {mean_val:.3f} is extreme"
            )
            assert var_val > 0.001, (
                f"{name} variance at t={t_check}: {var_val:.6f} is too low (possible collapse)"
            )
            assert var_val < 0.15, (
                f"{name} variance at t={t_check}: {var_val:.3f} is unreasonably high"
            )

    def test_cross_coordinate_correlations(self, cfg):
        """Qualitative correlation check: resistance and arousal are not
        strongly negatively correlated (r > -0.3)."""
        n_episodes = 1000
        t_check = 25
        all_dynamic = np.zeros((n_episodes, NUM_DYNAMIC))

        for seed in range(n_episodes):
            domain = Domain(seed % 5)
            traj = generate_episode(domain, seed, cfg)
            all_dynamic[seed] = traj.Z[t_check, NUM_TRAITS:]

        corr = np.corrcoef(all_dynamic.T)

        # resistance and arousal both rise under confrontational dynamics
        assert corr[DYN_RESIST, DYN_AROUSAL] > -0.3, (
            f"Expected resist-arousal not strongly negative, got {corr[DYN_RESIST, DYN_AROUSAL]:.3f}"
        )

    def test_all_coordinates_in_range(self, cfg):
        """Every coordinate at every timestep must be in [0, 1]."""
        for seed in range(100):
            domain = Domain(seed % 5)
            traj = generate_episode(domain, seed, cfg)
            assert np.all(traj.Z[:, NUM_TRAITS:] >= 0.0), f"Negative values in episode {seed}"
            assert np.all(traj.Z[:, NUM_TRAITS:] <= 1.0), f"Values > 1 in episode {seed}"
            assert np.all(traj.Z[:, :NUM_TRAITS] >= 0.0)
            assert np.all(traj.Z[:, :NUM_TRAITS] <= 1.0)


class TestEpisodeGeneration:
    def test_reproducibility(self, cfg):
        """Same seed produces identical trajectories."""
        t1 = generate_episode(Domain.Tutoring, 42, cfg)
        t2 = generate_episode(Domain.Tutoring, 42, cfg)
        np.testing.assert_array_equal(t1.Z, t2.Z)
        np.testing.assert_array_equal(t1.actions, t2.actions)
        np.testing.assert_array_equal(t1.time_gaps, t2.time_gaps)
        np.testing.assert_array_equal(t1.noise, t2.noise)

    def test_different_seeds(self, cfg):
        """Different seeds produce different trajectories."""
        t1 = generate_episode(Domain.Tutoring, 42, cfg)
        t2 = generate_episode(Domain.Tutoring, 43, cfg)
        assert not np.array_equal(t1.Z, t2.Z)

    def test_shapes(self, cfg):
        traj = generate_episode(Domain.MedTriage, 100, cfg)
        T = cfg.num_turns
        assert traj.Z.shape == (T + 1, NUM_TRAITS + NUM_DYNAMIC)
        assert traj.actions.shape == (T,)
        assert traj.time_gaps.shape == (T,)
        assert traj.noise.shape == (T, NUM_DYNAMIC)

    def test_time_gaps_in_range(self, cfg):
        traj = generate_episode(Domain.Persuasion, 77, cfg)
        assert np.all(traj.time_gaps >= cfg.tg_clip_min)
        assert np.all(traj.time_gaps <= cfg.tg_clip_max)
