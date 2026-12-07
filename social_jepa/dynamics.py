"""LID-Bench dynamics engine: latent state initialization, transition dynamics,
backfire gate, noise model, and episode generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from social_jepa.utils import (
    Action,
    Domain,
    LIDConfig,
    DYNAMIC_NAMES,
    DYN_AROUSAL,
    DYN_CONFUSE,
    DYN_LOAD,
    DYN_RESIST,
    DYN_STRESS,
    DYN_TRUST,
    NUM_DYNAMIC,
    NUM_TRAITS,
    TRAIT_EXP,
    TRAIT_OPEN,
    TRAIT_PAT,
    make_rng,
    sample_time_gap,
)


@dataclass
class EpisodeConfig:
    """Per-episode parameters (sampled once, fixed for the episode)."""
    domain: Domain
    seed: int
    traits: np.ndarray                    # shape (3,)
    initial_dynamic: np.ndarray           # shape (6,)
    equilibria: np.ndarray                # shape (6,), domain-specific mu_j
    jitter_multipliers: np.ndarray        # shape (9,), one per coupling constant
    action_coeff_jittered: np.ndarray     # shape (8, 6)
    kappa_tr_jittered: np.ndarray         # shape (8,)
    beta_res_jittered: np.ndarray         # shape (8,)
    coupling_jittered: Dict[str, float] = field(default_factory=dict)


@dataclass
class Trajectory:
    """Full episode trajectory."""
    episode_config: EpisodeConfig
    Z: np.ndarray          # shape (T+1, 9): full latent states (traits + dynamic)
    actions: np.ndarray    # shape (T,): action indices
    time_gaps: np.ndarray  # shape (T,): raw time gaps
    noise: np.ndarray      # shape (T, 6): realized process noise


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def backfire_gate(
    arousal: float,
    resistance: float,
    w_ga: float = 3.0,
    w_gr: float = 4.0,
    b_bf: float = 3.5,
) -> float:
    """Compute gamma_bf = sigma(w_ga * arousal + w_gr * resistance - b_bf)."""
    return float(sigmoid(w_ga * arousal + w_gr * resistance - b_bf))


def compute_drift(
    dynamic: np.ndarray,
    traits: np.ndarray,
    action: int,
    ep: EpisodeConfig,
    cfg: LIDConfig,
) -> np.ndarray:
    """Compute the 6-dim drift vector d_j for one timestep.

    Parameters
    ----------
    dynamic : shape (6,) current dynamic coordinates
    traits  : shape (3,) episode traits
    action  : action index
    ep      : per-episode config (jittered coefficients, equilibria)
    cfg     : global config (gate params, mean-reversion rates)
    """
    tr = dynamic[DYN_TRUST]
    res = dynamic[DYN_RESIST]
    ar = dynamic[DYN_AROUSAL]
    ld = dynamic[DYN_LOAD]
    cf = dynamic[DYN_CONFUSE]
    st = dynamic[DYN_STRESS]

    z_open = traits[TRAIT_OPEN]
    z_pat = traits[TRAIT_PAT]
    z_exp = traits[TRAIT_EXP]

    alpha = ep.action_coeff_jittered[action]  # (6,)
    kappa = ep.kappa_tr_jittered[action]
    beta_r = ep.beta_res_jittered[action]
    eq = ep.equilibria
    cp = ep.coupling_jittered
    mr = cfg.mean_reversion_rates

    gamma_bf = backfire_gate(ar, res, cfg.w_ga, cfg.w_gr, cfg.b_bf)

    drift = np.zeros(NUM_DYNAMIC)

    drift[DYN_TRUST] = (
        alpha[DYN_TRUST] * (1.0 - gamma_bf)
        - kappa * gamma_bf * res * (1.0 - cp["c_open"] * z_open)
        - mr["trust"] * (tr - eq[DYN_TRUST])
    )

    drift[DYN_RESIST] = (
        alpha[DYN_RESIST] * ar
        - beta_r * tr
        + cp["stress_to_resist"] * st
        - mr["resistance"] * (res - eq[DYN_RESIST])
    )

    drift[DYN_AROUSAL] = (
        alpha[DYN_AROUSAL]
        + cp["confusion_to_arousal"] * cf
        - mr["arousal"] * (ar - eq[DYN_AROUSAL])
    )

    drift[DYN_LOAD] = (
        alpha[DYN_LOAD]
        + cp["confusion_to_load"] * cf
        - cp["patience_trust_to_load"] * z_pat * tr
        - mr["load"] * (ld - eq[DYN_LOAD])
    )

    drift[DYN_CONFUSE] = (
        alpha[DYN_CONFUSE]
        - cp["expertise_trust_to_confusion"] * z_exp * tr
        + cp["load_noexp_to_confusion"] * ld * (1.0 - z_exp)
        - mr["confusion"] * (cf - eq[DYN_CONFUSE])
    )

    drift[DYN_STRESS] = (
        alpha[DYN_STRESS]
        + cp["resist_arousal_to_stress"] * res * ar
        - cp["trust_to_stress"] * tr
        - mr["stress"] * (st - eq[DYN_STRESS])
    )

    return drift


def sample_noise(
    arousal: float,
    rng: np.random.Generator,
    cfg: LIDConfig,
) -> np.ndarray:
    """Sample diagonal, arousal-dependent process noise."""
    sigma = cfg.sigma_base * (1.0 + cfg.eta * arousal)
    return rng.normal(0.0, sigma, size=NUM_DYNAMIC)


def step(
    dynamic: np.ndarray,
    traits: np.ndarray,
    action: int,
    delta_t: float,
    ep: EpisodeConfig,
    cfg: LIDConfig,
    noise: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Advance dynamic state by one step.

    Returns (new_dynamic, realized_noise).
    """
    drift = compute_drift(dynamic, traits, action, ep, cfg)

    if noise is None:
        assert rng is not None, "Must provide either noise or rng"
        noise = sample_noise(dynamic[DYN_AROUSAL], rng, cfg)

    new_dynamic = dynamic + drift * delta_t + noise
    new_dynamic = np.clip(new_dynamic, 0.0, 1.0)
    return new_dynamic, noise


def sample_traits(rng: np.random.Generator, cfg: LIDConfig) -> np.ndarray:
    """Sample 3 trait coordinates from Beta distributions."""
    traits = np.zeros(NUM_TRAITS)
    ordered_traits = ["openness", "patience", "expertise"]
    for i, name in enumerate(ordered_traits):
        bp = cfg.trait_dists[name]
        traits[i] = rng.beta(bp.alpha, bp.beta)
    return traits


def sample_initial_dynamic(
    rng: np.random.Generator,
    cfg: LIDConfig,
    domain: Domain,
) -> np.ndarray:
    """Sample initial dynamic coordinates, applying domain-specific overrides."""
    dynamic = np.zeros(NUM_DYNAMIC)
    coord_order = DYNAMIC_NAMES  # trust, resistance, arousal, load, confusion, stress

    overrides = cfg.domain_init_overrides.get(domain.name, {})

    for i, coord in enumerate(coord_order):
        if coord in overrides:
            bp = overrides[coord]
        else:
            bp = cfg.init_dynamic_dists[coord]
        dynamic[i] = rng.beta(bp.alpha, bp.beta)

    return dynamic


def get_equilibria(cfg: LIDConfig, domain: Domain) -> np.ndarray:
    """Return the 6-dim domain-specific equilibrium vector."""
    eq_dict = cfg.domain_equilibria[domain.name]
    eq = np.zeros(NUM_DYNAMIC)
    for i, coord in enumerate(DYNAMIC_NAMES):
        eq[i] = eq_dict[coord]
    return eq


def _build_action_coeff_matrix(cfg: LIDConfig) -> np.ndarray:
    """Build (8, 6) matrix of action-effect coefficients from config."""
    mat = np.zeros((len(Action), NUM_DYNAMIC))
    for a in Action:
        mat[a] = cfg.action_coefficients[a.name]
    return mat


def _build_secondary_vector(mapping: Dict[str, float]) -> np.ndarray:
    """Build (8,) vector from action-name -> float mapping."""
    vec = np.zeros(len(Action))
    for a in Action:
        vec[a] = mapping[a.name]
    return vec


def _coupling_keys() -> List[str]:
    return [
        "c_open", "stress_to_resist", "confusion_to_arousal",
        "confusion_to_load", "patience_trust_to_load",
        "expertise_trust_to_confusion", "load_noexp_to_confusion",
        "resist_arousal_to_stress", "trust_to_stress",
    ]


def sample_jitter(rng: np.random.Generator, cfg: LIDConfig) -> Dict[str, float]:
    """Sample per-episode jitter multipliers for the nine coupling constants.

    Each multiplier is 1 + U(-j, +j) where j = jitter_fraction. The action
    coefficients, kappa_tr and beta_res are jittered in make_episode_config.
    """
    j = cfg.jitter_fraction
    multipliers = {}
    for key in _coupling_keys():
        multipliers[key] = 1.0 + rng.uniform(-j, j)
    return multipliers


def make_episode_config(
    domain: Domain,
    seed: int,
    cfg: LIDConfig,
    rng: Optional[np.random.Generator] = None,
) -> EpisodeConfig:
    """Sample all per-episode randomness and build an EpisodeConfig."""
    if rng is None:
        rng = make_rng(seed)

    traits = sample_traits(rng, cfg)
    init_dyn = sample_initial_dynamic(rng, cfg, domain)
    equilibria = get_equilibria(cfg, domain)

    jitter_mults = sample_jitter(rng, cfg)

    base_alpha = _build_action_coeff_matrix(cfg)
    base_kappa = _build_secondary_vector(cfg.kappa_tr)
    base_beta_r = _build_secondary_vector(cfg.beta_res)

    # Each action coefficient, kappa_tr and beta_res entry gets its own
    # multiplier 1 + U(-j, +j), drawn for every entry so the RNG draw order
    # does not depend on which entries are zero. Zero entries stay zero.
    j = cfg.jitter_fraction
    alpha_jitter = 1.0 + rng.uniform(-j, j, size=base_alpha.shape)
    alpha_jitter[base_alpha == 0] = 1.0
    action_coeff_jittered = base_alpha * alpha_jitter

    kappa_jitter = 1.0 + rng.uniform(-j, j, size=base_kappa.shape)
    kappa_jitter[base_kappa == 0] = 1.0
    kappa_tr_jittered = base_kappa * kappa_jitter

    beta_r_jitter = 1.0 + rng.uniform(-j, j, size=base_beta_r.shape)
    beta_r_jitter[base_beta_r == 0] = 1.0
    beta_res_jittered = base_beta_r * beta_r_jitter

    coupling_jittered = {}
    for key in _coupling_keys():
        base_val = getattr(cfg, key)
        coupling_jittered[key] = base_val * jitter_mults[key]

    return EpisodeConfig(
        domain=domain,
        seed=seed,
        traits=traits,
        initial_dynamic=init_dyn,
        equilibria=equilibria,
        jitter_multipliers=np.array(list(jitter_mults.values())),
        action_coeff_jittered=action_coeff_jittered,
        kappa_tr_jittered=kappa_tr_jittered,
        beta_res_jittered=beta_res_jittered,
        coupling_jittered=coupling_jittered,
    )


def generate_episode(
    domain: Domain,
    seed: int,
    cfg: LIDConfig,
    action_sequence: Optional[np.ndarray] = None,
    time_gap_sequence: Optional[np.ndarray] = None,
    noise_sequence: Optional[np.ndarray] = None,
) -> Trajectory:
    """Generate a full episode trajectory.

    Parameters
    ----------
    domain : which domain to simulate
    seed   : random seed (deterministic reproduction)
    cfg    : global LID-Bench config
    action_sequence  : optional pre-specified actions, shape (T,)
    time_gap_sequence: optional pre-specified time gaps, shape (T,)
    noise_sequence   : optional pre-specified noise, shape (T, 6)

    Returns
    -------
    Trajectory with Z (T+1, 9), actions (T,), time_gaps (T,), noise (T, 6).
    """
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

        # Uniform-random actions unless action_sequence is given
        # (policy.generate_episode_with_policy samples from π_b).
        if action_sequence is not None:
            a = int(action_sequence[t])
        else:
            a = int(rng.integers(0, len(Action)))
        actions[t] = a

        if time_gap_sequence is not None:
            dt = time_gap_sequence[t]
        else:
            dt = sample_time_gap(rng, cfg)
        time_gaps[t] = dt

        noise_t = noise_sequence[t] if noise_sequence is not None else None

        new_dynamic, realized = step(
            dynamic, traits, a, dt, ep, cfg, noise=noise_t, rng=rng,
        )
        realized_noise[t] = realized

        # Traits are constant within an episode.
        Z[t + 1, :NUM_TRAITS] = traits
        Z[t + 1, NUM_TRAITS:] = new_dynamic

    return Trajectory(
        episode_config=ep,
        Z=Z,
        actions=actions,
        time_gaps=time_gaps,
        noise=realized_noise,
    )
