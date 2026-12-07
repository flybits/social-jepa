"""OOD shift mechanisms for LID-Bench.

Each shift changes one mechanism and holds the others at their ID defaults:
- Noise: content-word dropout and filler sentences in the user text.
- Delay: a geometric delay kernel spreads each step's drift over later
  transitions.
- Threshold: the backfire-gate bias b_bf is lowered from 3.5 to 2.0 or
  2.5, so backfire is more frequent.
- Rare: initial arousal and resistance are drawn from Beta(4, 2), which
  oversamples the backfire region.
- Family: a hard-threshold backfire gate and quadratic coupling.

Delay and Family episodes also draw actions uniformly at random.
"""

from __future__ import annotations

import copy
from typing import List, Optional

import numpy as np

from social_jepa.utils import (
    Action,
    BetaParams,
    Domain,
    LIDConfig,
    DYN_AROUSAL,
    DYN_CONFUSE,
    DYN_LOAD,
    DYN_RESIST,
    DYN_STRESS,
    DYN_TRUST,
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
)


# Shift-Threshold: lower backfire-gate bias

def apply_shift_threshold(cfg: LIDConfig, b_bf: float) -> LIDConfig:
    """Return a copy of cfg with the backfire-gate bias b_bf replaced."""
    cfg = copy.deepcopy(cfg)
    cfg.b_bf = b_bf
    return cfg


# Shift-Delay: geometric delay kernel on drifts

def _geometric_kernel(rho_delay: float, L: int) -> np.ndarray:
    """Normalized geometric kernel h(ell) for ell = 0..L."""
    raw = np.array([(1 - rho_delay) * rho_delay**ell for ell in range(L + 1)])
    return raw / raw.sum()


def step_with_delay(
    dynamic: np.ndarray,
    traits: np.ndarray,
    action: int,
    delta_t: float,
    ep: EpisodeConfig,
    cfg: LIDConfig,
    drift_history: List[np.ndarray],
    kernel: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    noise: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-step transition with delay kernel applied to drifts.

    Returns (new_dynamic, realized_noise, current_drift).
    """
    current_drift = compute_drift(dynamic, traits, action, ep, cfg)
    drift_history.append(current_drift)

    # d_delayed = sum_{ell=0}^{L} h(ell) * drift_{t-ell}. Before L drifts
    # exist, the sum runs over the available ones without renormalizing h.
    delayed_drift = np.zeros(NUM_DYNAMIC)
    for ell in range(min(len(kernel), len(drift_history))):
        idx = len(drift_history) - 1 - ell
        delayed_drift += kernel[ell] * drift_history[idx]

    from social_jepa.dynamics import sample_noise as _sample_noise
    if noise is None:
        assert rng is not None
        noise = _sample_noise(dynamic[DYN_AROUSAL], rng, cfg)

    new_dynamic = dynamic + delayed_drift * delta_t + noise
    new_dynamic = np.clip(new_dynamic, 0.0, 1.0)
    return new_dynamic, noise, current_drift


def generate_episode_shift_delay(
    domain: Domain,
    seed: int,
    cfg: LIDConfig,
    rho_delay: float,
    L: int = 3,
    action_sequence: Optional[np.ndarray] = None,
    time_gap_sequence: Optional[np.ndarray] = None,
) -> Trajectory:
    """Generate an episode under Shift-Delay.

    Actions are uniform random unless action_sequence is given.
    """
    rng = make_rng(seed)
    T = cfg.num_turns

    ep = make_episode_config(domain, seed, cfg, rng)
    kernel = _geometric_kernel(rho_delay, L)

    Z = np.zeros((T + 1, NUM_TRAITS + NUM_DYNAMIC))
    actions = np.zeros(T, dtype=np.int32)
    time_gaps = np.zeros(T)
    realized_noise = np.zeros((T, NUM_DYNAMIC))

    Z[0, :NUM_TRAITS] = ep.traits
    Z[0, NUM_TRAITS:] = ep.initial_dynamic

    drift_history: List[np.ndarray] = []

    for t in range(T):
        dynamic = Z[t, NUM_TRAITS:].copy()
        traits = Z[t, :NUM_TRAITS]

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

        new_dynamic, noise_real, _ = step_with_delay(
            dynamic, traits, a, dt, ep, cfg,
            drift_history, kernel, rng=rng,
        )
        realized_noise[t] = noise_real

        Z[t + 1, :NUM_TRAITS] = traits
        Z[t + 1, NUM_TRAITS:] = new_dynamic

    return Trajectory(
        episode_config=ep,
        Z=Z,
        actions=actions,
        time_gaps=time_gaps,
        noise=realized_noise,
    )


# Shift-Noise: post-rendering observation corruption

def apply_word_dropout(text: str, rate: float, rng: np.random.Generator) -> str:
    """Replace content words with [...] at the given rate.

    Operates on whitespace-tokenized words and skips an English stopword
    list; does not respect subword (BPE) boundaries.
    """
    words = text.split()
    if len(words) == 0:
        return text

    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "shall", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "before", "after", "and", "but", "or", "nor", "not", "so", "yet",
        "both", "either", "neither", "each", "every", "all", "any", "few",
        "more", "most", "other", "some", "such", "no", "only", "own", "same",
        "than", "too", "very", "just", "i", "you", "he", "she", "it", "we",
        "they", "me", "him", "her", "us", "them", "my", "your", "his", "its",
        "our", "their", "this", "that", "these", "those",
    }

    result = []
    for w in words:
        if w.lower() not in STOPWORDS and rng.random() < rate:
            result.append("[...]")
        else:
            result.append(w)
    return " ".join(result)


_DEFAULT_FILLERS = [
    "The weather has been quite nice lately.",
    "I was just thinking about something unrelated.",
    "By the way, that reminds me of an old story.",
    "Anyway, moving on from that tangent.",
    "I heard something interesting the other day.",
    "It's funny how things work out sometimes.",
    "My neighbor was telling me about their garden yesterday.",
    "I keep forgetting to water my plants.",
    "There's a new coffee shop that opened down the street.",
    "Speaking of which, I need to get groceries later.",
    "I wonder if it'll rain this weekend.",
    "The traffic was terrible this morning.",
    "I've been meaning to reorganize my bookshelf.",
    "Someone at the store was playing music really loudly.",
    "I had the strangest dream last night.",
    "My phone battery keeps dying so fast these days.",
    "I noticed they repainted the building across the road.",
    "Sorry, I got distracted for a second there.",
    "That reminds me of a movie I watched recently.",
    "I can never remember where I put my keys.",
    "The sunset was really beautiful yesterday evening.",
    "I've been trying to read more books this year.",
    "There was a stray cat outside my window this morning.",
    "I think the seasons are changing earlier than usual.",
    "My friend just got back from a trip overseas.",
    "I should probably clean my apartment this weekend.",
    "The news has been so overwhelming lately.",
    "I keep meaning to try that new restaurant nearby.",
    "Apparently there's a festival happening next month.",
    "I always forget how long the commute takes.",
    "The power went out briefly in my building last night.",
    "I've been sleeping terribly this whole week.",
    "Someone left their umbrella at the office again.",
    "I really need to fix the squeaky door in my hallway.",
    "The park near my house is so peaceful in the morning.",
    "I just realized I missed my dentist appointment.",
    "They changed the menu at that place I used to like.",
    "I can hear construction noise from somewhere nearby.",
    "My old college roommate just messaged me out of nowhere.",
    "I think I left the oven on, but I'm not sure.",
]


def inject_filler(text: str, max_fillers: int, rng: np.random.Generator) -> str:
    """Insert 0..max_fillers irrelevant filler sentences into the text.

    The fillers go in as one block at an interior sentence boundary ('. ').
    They end in a period and are joined with '. ', so each inserted filler
    is followed by '..'. A text with no '. ' gets the fillers appended.
    """
    n = rng.integers(0, max_fillers + 1)
    if n == 0:
        return text
    chosen = rng.choice(_DEFAULT_FILLERS, size=n, replace=False)
    sentences = text.split(". ")
    if len(sentences) <= 1:
        return text + " " + " ".join(chosen)
    insert_pos = rng.integers(1, len(sentences))
    sentences = sentences[:insert_pos] + list(chosen) + sentences[insert_pos:]
    return ". ".join(sentences)


def apply_shift_noise(
    text: str,
    rng: np.random.Generator,
    word_dropout_rate: float = 0.15,
    max_fillers: int = 2,
) -> str:
    """Apply Shift-Noise perturbations to rendered text.

    Applies: (1) content-word dropout, (2) filler injection.
    """
    text = apply_word_dropout(text, word_dropout_rate, rng)
    text = inject_filler(text, max_fillers, rng)
    return text


# Shift-Rare: modified initial-state distributions

def apply_shift_rare(cfg: LIDConfig) -> LIDConfig:
    """Return a new config with initial arousal/resistance shifted to Beta(4,2).

    This oversamples the backfire region.
    """
    cfg = copy.deepcopy(cfg)
    rare_bp = BetaParams(alpha=4, beta=2)
    for dom in cfg.domain_init_overrides:
        cfg.domain_init_overrides[dom]["arousal"] = rare_bp
        cfg.domain_init_overrides[dom]["resistance"] = rare_bp
    # Also override defaults for domains without explicit overrides
    cfg.init_dynamic_dists["arousal"] = rare_bp
    cfg.init_dynamic_dists["resistance"] = rare_bp
    return cfg


# Shift-Family: alternative transition function

# Calibration constants for Shift-Family, chosen so that the marginal Z
# distributions stay close to ID. Squaring terms in [0, 1] weakens the
# coupling, and the hard gate gives no backfire below the threshold.
_FAMILY_KAPPA_SCALE = 8.0   # backfire penalty (kappa term in trust drift)
_FAMILY_BETA_SCALE = 0.8    # resistance damping by trust


def compute_drift_family(
    dynamic: np.ndarray,
    traits: np.ndarray,
    action: int,
    ep: EpisodeConfig,
    cfg: LIDConfig,
) -> np.ndarray:
    """Alternative transition function for Shift-Family.

    Two changes from ID:
    - Sigmoid backfire gate -> hard threshold (indicator function).
    - Linear coupling -> quadratic coupling: each coupling term squares its
      state factor (e.g. res^2 in the backfire penalty, (z_pat * tr)^2 in
      the load drift), and the backfire penalty and the trust damping of
      resistance are rescaled by _FAMILY_KAPPA_SCALE and _FAMILY_BETA_SCALE.
      The action terms (alpha) are unchanged.

    Mean reversion is the same as ID: -mr*z + mr*eq equals -mr*(z - eq).
    """
    tr = dynamic[DYN_TRUST]
    res = dynamic[DYN_RESIST]
    ar = dynamic[DYN_AROUSAL]
    ld = dynamic[DYN_LOAD]
    cf = dynamic[DYN_CONFUSE]
    st = dynamic[DYN_STRESS]

    z_open = traits[0]
    z_pat = traits[1]
    z_exp = traits[2]

    alpha = ep.action_coeff_jittered[action]
    kappa = ep.kappa_tr_jittered[action]
    beta_r = ep.beta_res_jittered[action]
    eq = ep.equilibria
    cp = ep.coupling_jittered
    mr = cfg.mean_reversion_rates

    # Hard threshold gate instead of sigmoid
    gate_val = cfg.w_ga * ar + cfg.w_gr * res - cfg.b_bf
    gamma_bf = 1.0 if gate_val > 0 else 0.0

    drift = np.zeros(NUM_DYNAMIC)

    # Backfire penalty scaled by _FAMILY_KAPPA_SCALE to compensate for
    # res^2 < res and the sharper hard-threshold gate.
    drift[DYN_TRUST] = (
        alpha[DYN_TRUST] * (1.0 - gamma_bf)
        - _FAMILY_KAPPA_SCALE * kappa * gamma_bf * (res ** 2) * (1.0 - cp["c_open"] * z_open)
        - mr["trust"] * tr + mr["trust"] * eq[DYN_TRUST]
    )

    drift[DYN_RESIST] = (
        alpha[DYN_RESIST] * ar
        - _FAMILY_BETA_SCALE * beta_r * (tr ** 2)
        + cp["stress_to_resist"] * (st ** 2)
        - mr["resistance"] * res + mr["resistance"] * eq[DYN_RESIST]
    )

    drift[DYN_AROUSAL] = (
        alpha[DYN_AROUSAL]
        + cp["confusion_to_arousal"] * (cf ** 2)
        - mr["arousal"] * ar + mr["arousal"] * eq[DYN_AROUSAL]
    )

    drift[DYN_LOAD] = (
        alpha[DYN_LOAD]
        + cp["confusion_to_load"] * (cf ** 2)
        - cp["patience_trust_to_load"] * (z_pat * tr) ** 2
        - mr["load"] * ld + mr["load"] * eq[DYN_LOAD]
    )

    drift[DYN_CONFUSE] = (
        alpha[DYN_CONFUSE]
        - cp["expertise_trust_to_confusion"] * (z_exp * tr) ** 2
        + cp["load_noexp_to_confusion"] * (ld * (1.0 - z_exp)) ** 2
        - mr["confusion"] * cf + mr["confusion"] * eq[DYN_CONFUSE]
    )

    drift[DYN_STRESS] = (
        alpha[DYN_STRESS]
        + cp["resist_arousal_to_stress"] * (res * ar) ** 2
        - cp["trust_to_stress"] * (tr ** 2)
        - mr["stress"] * st + mr["stress"] * eq[DYN_STRESS]
    )

    return drift


def step_family(
    dynamic: np.ndarray,
    traits: np.ndarray,
    action: int,
    delta_t: float,
    ep: EpisodeConfig,
    cfg: LIDConfig,
    rng: Optional[np.random.Generator] = None,
    noise: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-step transition under the Shift-Family alternative dynamics."""
    drift = compute_drift_family(dynamic, traits, action, ep, cfg)

    if noise is None:
        assert rng is not None
        from social_jepa.dynamics import sample_noise
        noise = sample_noise(dynamic[DYN_AROUSAL], rng, cfg)

    new_dynamic = dynamic + drift * delta_t + noise
    new_dynamic = np.clip(new_dynamic, 0.0, 1.0)
    return new_dynamic, noise


def generate_episode_shift_family(
    domain: Domain,
    seed: int,
    cfg: LIDConfig,
    action_sequence: Optional[np.ndarray] = None,
    time_gap_sequence: Optional[np.ndarray] = None,
) -> Trajectory:
    """Generate an episode under Shift-Family (alternative transition function).

    Actions are uniform random unless action_sequence is given.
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

        new_dynamic, noise_real = step_family(
            dynamic, traits, a, dt, ep, cfg, rng=rng,
        )
        realized_noise[t] = noise_real

        Z[t + 1, :NUM_TRAITS] = traits
        Z[t + 1, NUM_TRAITS:] = new_dynamic

    return Trajectory(
        episode_config=ep,
        Z=Z,
        actions=actions,
        time_gaps=time_gaps,
        noise=realized_noise,
    )
