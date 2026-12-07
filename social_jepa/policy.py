"""Behavior policy: structured + exploration mixture with coverage tracking.

π_b = (1 - ρ)·π_struct + ρ·π_explore.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from social_jepa.utils import (
    Domain,
    LIDConfig,
    DYN_AROUSAL,
    DYN_RESIST,
    DYN_TRUST,
    NUM_ACTIONS,
    NUM_DYNAMIC,
    NUM_TRAITS,
    make_rng,
    sample_time_gap,
)
from social_jepa.dynamics import (
    EpisodeConfig,
    Trajectory,
    compute_drift,
    make_episode_config,
    step,
)


def _bin_index(value: float, thresholds: list[float]) -> int:
    """Return bin index: 0 = low, 1 = mid, ..., len(thresholds) = high."""
    for i, t in enumerate(thresholds):
        if value < t:
            return i
    return len(thresholds)


def compute_latent_bin(
    dynamic: np.ndarray,
    cfg: LIDConfig,
) -> int:
    """Map the current dynamic state to one of 12 latent regime bins.

    Bins 0-8: 3x3 grid on (arousal, resistance), {low, med, high}^2.
    Bins 9-11: near backfire boundary, stratified by trust {low, med, high}.

    A state is assigned to a boundary bin (9-11) if it falls within
    boundary_half_width of the gate decision boundary.  Otherwise it falls
    into the 3x3 grid (bins 0-8).
    """
    ar = dynamic[DYN_AROUSAL]
    res = dynamic[DYN_RESIST]
    tr = dynamic[DYN_TRUST]

    gate_val = cfg.w_ga * ar + cfg.w_gr * res - cfg.b_bf
    if abs(gate_val) <= cfg.boundary_half_width:
        trust_bin = _bin_index(tr, cfg.trust_thresholds)  # 0, 1, 2
        return 9 + trust_bin

    ar_bin = _bin_index(ar, cfg.arousal_thresholds)   # 0, 1, 2
    res_bin = _bin_index(res, cfg.resistance_thresholds)  # 0, 1, 2
    return ar_bin * 3 + res_bin


NUM_LATENT_BINS = 12


def compute_time_gap_bin(delta_t: float, cfg: LIDConfig) -> int:
    """Map a time gap to bin 0 (short), 1 (medium), or 2 (long)."""
    return _bin_index(delta_t, cfg.time_gap_thresholds)


NUM_TIME_GAP_BINS = 3


def cell_index(action: int, latent_bin: int, tg_bin: int) -> int:
    """Flat index into the 288-cell coverage array (8 actions x 12 latent x 3 tg)."""
    return action * (NUM_LATENT_BINS * NUM_TIME_GAP_BINS) + latent_bin * NUM_TIME_GAP_BINS + tg_bin


TOTAL_CELLS = NUM_ACTIONS * NUM_LATENT_BINS * NUM_TIME_GAP_BINS  # 288


@dataclass
class CoverageTracker:
    """Counts (action, latent_bin, time_gap_bin) visits."""
    counts: np.ndarray = field(default_factory=lambda: np.zeros(TOTAL_CELLS, dtype=np.int64))

    def record(self, action: int, latent_bin: int, tg_bin: int) -> None:
        idx = cell_index(action, latent_bin, tg_bin)
        self.counts[idx] += 1


def action_utility(
    dynamic: np.ndarray,
    traits: np.ndarray,
    ep: EpisodeConfig,
    cfg: LIDConfig,
) -> np.ndarray:
    """Compute u(a, Z_t) for all actions.

    u(a, Z_t) = w_r^T clip(Z_t^dynamic + d(Z_t, a), 0, 1)

    is the reward of the noise-free next state at unit time gap. It is not
    the expected next state: the dynamics add noise before clipping.
    """
    utilities = np.zeros(NUM_ACTIONS)
    for a in range(NUM_ACTIONS):
        drift = compute_drift(dynamic, traits, a, ep, cfg)
        expected_next = np.clip(dynamic + drift * 1.0, 0.0, 1.0)
        utilities[a] = cfg.reward_weights @ expected_next
    return utilities


def pi_struct(
    dynamic: np.ndarray,
    traits: np.ndarray,
    ep: EpisodeConfig,
    cfg: LIDConfig,
) -> np.ndarray:
    """Structured policy: softmax(beta_pi * u) over action utilities u.

    Returns a probability distribution over actions, shape (8,).
    """
    u = action_utility(dynamic, traits, ep, cfg)
    u_shifted = u - u.max()  # numerical stability
    exp_u = np.exp(cfg.beta_pi * u_shifted)
    return exp_u / exp_u.sum()


def pi_explore(
    dynamic: np.ndarray,
    delta_t: float,
    cfg: LIDConfig,
    coverage: Optional[CoverageTracker] = None,
) -> np.ndarray:
    """Exploration policy: uniform, up-weighted toward under-visited cells.

    Without coverage, returns uniform. With coverage, action a gets weight
    1 + (n_min - count) when its (a, latent_bin, tg_bin) cell has fewer
    than n_min visits, and weight 1 otherwise.
    """
    probs = np.ones(NUM_ACTIONS, dtype=np.float64)

    if coverage is not None:
        latent_bin = compute_latent_bin(dynamic, cfg)
        tg_bin = compute_time_gap_bin(delta_t, cfg)

        for a in range(NUM_ACTIONS):
            idx = cell_index(a, latent_bin, tg_bin)
            count = coverage.counts[idx]
            if count < cfg.n_min:
                probs[a] += max(0.0, cfg.n_min - count)

    probs /= probs.sum()
    return probs


def pi_mixture(
    dynamic: np.ndarray,
    traits: np.ndarray,
    delta_t: float,
    ep: EpisodeConfig,
    cfg: LIDConfig,
    coverage: Optional[CoverageTracker] = None,
) -> np.ndarray:
    """Mixture behavior policy: (1-rho)*pi_struct + rho*pi_explore."""
    p_struct = pi_struct(dynamic, traits, ep, cfg)
    p_explore = pi_explore(dynamic, delta_t, cfg, coverage)
    return (1.0 - cfg.rho) * p_struct + cfg.rho * p_explore


def sample_action(
    dynamic: np.ndarray,
    traits: np.ndarray,
    delta_t: float,
    ep: EpisodeConfig,
    cfg: LIDConfig,
    rng: np.random.Generator,
    coverage: Optional[CoverageTracker] = None,
) -> int:
    """Sample a single action from the mixture policy."""
    probs = pi_mixture(dynamic, traits, delta_t, ep, cfg, coverage)
    return int(rng.choice(NUM_ACTIONS, p=probs))


def generate_episode_with_policy(
    domain: Domain,
    seed: int,
    cfg: LIDConfig,
    coverage: Optional[CoverageTracker] = None,
) -> Trajectory:
    """Generate a full episode with actions sampled from the mixture policy
    π_b (vs uniform random sampling in dynamics.generate_episode)."""
    rng = make_rng(seed)
    T = cfg.num_turns

    ep = make_episode_config(domain, seed, cfg, rng)

    Z = np.zeros((T + 1, NUM_TRAITS + NUM_DYNAMIC))
    actions = np.zeros(T, dtype=np.int32)
    time_gaps = np.zeros(T)
    realized_noise = np.zeros((T, NUM_DYNAMIC))

    Z[0, :NUM_TRAITS] = ep.traits
    Z[0, NUM_TRAITS:] = ep.initial_dynamic

    for t in range(T):
        dynamic = Z[t, NUM_TRAITS:].copy()
        traits = Z[t, :NUM_TRAITS]

        # The time gap is drawn before the action because pi_explore bins on it.
        dt = sample_time_gap(rng, cfg)
        time_gaps[t] = dt

        a = sample_action(dynamic, traits, dt, ep, cfg, rng, coverage)
        actions[t] = a

        if coverage is not None:
            latent_bin = compute_latent_bin(dynamic, cfg)
            tg_bin = compute_time_gap_bin(dt, cfg)
            coverage.record(a, latent_bin, tg_bin)

        new_dynamic, noise_realized = step(
            dynamic, traits, a, dt, ep, cfg, rng=rng,
        )
        realized_noise[t] = noise_realized

        Z[t + 1, :NUM_TRAITS] = traits
        Z[t + 1, NUM_TRAITS:] = new_dynamic

    return Trajectory(
        episode_config=ep,
        Z=Z,
        actions=actions,
        time_gaps=time_gaps,
        noise=realized_noise,
    )
