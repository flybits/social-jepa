"""Shared utilities: config loading, seed management, constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml


class Action(IntEnum):
    Clarify = 0
    Validate = 1
    Correct = 2
    Reframe = 3
    Summarize = 4
    Boundary = 5
    SuggestNext = 6
    Wait = 7


class Domain(IntEnum):
    Tutoring = 0
    MedTriage = 1
    CustomerService = 2
    CareerMentoring = 3
    Persuasion = 4


DOMAIN_NAMES = [d.name for d in Domain]
ACTION_NAMES = [a.name for a in Action]
NUM_ACTIONS = len(Action)

# Dynamic coordinate indices within the 6-dim dynamic sub-vector
DYN_TRUST = 0
DYN_RESIST = 1
DYN_AROUSAL = 2
DYN_LOAD = 3
DYN_CONFUSE = 4
DYN_STRESS = 5
NUM_DYNAMIC = 6

# Trait indices within the 3-dim trait sub-vector
TRAIT_OPEN = 0
TRAIT_PAT = 1
TRAIT_EXP = 2
NUM_TRAITS = 3

LATENT_DIM = NUM_TRAITS + NUM_DYNAMIC

# Coordinate names in index order; also the config keys and the suffixes of
# the Z_t_* Parquet columns.
DYNAMIC_NAMES = ["trust", "resistance", "arousal", "load", "confusion", "stress"]
TRAIT_NAMES = ["openness", "patience", "expertise"]


@dataclass
class BetaParams:
    alpha: float
    beta: float


@dataclass
class LIDConfig:
    """Full configuration for the LID-Bench generator, loaded from YAML."""

    trait_dists: Dict[str, BetaParams] = field(default_factory=dict)

    # ID defaults; domain_init_overrides takes precedence per coordinate.
    init_dynamic_dists: Dict[str, BetaParams] = field(default_factory=dict)

    # Action-effect coefficients: action_name -> [6 floats]
    action_coefficients: Dict[str, List[float]] = field(default_factory=dict)

    # Per-action backfire penalty on trust (kappa_tr) and trust damping of
    # resistance (beta_res).
    kappa_tr: Dict[str, float] = field(default_factory=dict)
    beta_res: Dict[str, float] = field(default_factory=dict)

    # Backfire gate
    w_ga: float = 3.0
    w_gr: float = 4.0
    b_bf: float = 3.5

    # Coupling constants
    c_open: float = 0.4
    stress_to_resist: float = 0.03
    confusion_to_arousal: float = 0.04
    confusion_to_load: float = 0.03
    patience_trust_to_load: float = 0.02
    expertise_trust_to_confusion: float = 0.03
    load_noexp_to_confusion: float = 0.02
    resist_arousal_to_stress: float = 0.04
    trust_to_stress: float = 0.02

    mean_reversion_rates: Dict[str, float] = field(default_factory=dict)

    # Domain equilibria: domain_name -> {coord_name -> float}
    domain_equilibria: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Domain init overrides: domain_name -> {coord_name -> BetaParams}
    domain_init_overrides: Dict[str, Dict[str, BetaParams]] = field(default_factory=dict)

    # Process noise std: sigma_base * (1 + eta * arousal)
    sigma_base: float = 0.02
    eta: float = 0.5

    # Time gap: two-component log-normal mixture, clipped to [tg_clip_min, tg_clip_max]
    tg_short_weight: float = 0.7
    tg_short_mu: float = 0.0
    tg_short_sigma: float = 0.5
    tg_long_weight: float = 0.3
    tg_long_mu: float = 1.5
    tg_long_sigma: float = 0.8
    tg_clip_min: float = 0.1
    tg_clip_max: float = 20.0

    jitter_fraction: float = 0.15

    # Policy
    rho: float = 0.3
    beta_pi: float = 3.0
    reward_weights: np.ndarray = field(default_factory=lambda: np.array([1.0, -0.8, -0.2, -0.3, -0.5, -0.6]))
    n_min: int = 5

    # Regime bins
    arousal_thresholds: List[float] = field(default_factory=lambda: [0.33, 0.67])
    resistance_thresholds: List[float] = field(default_factory=lambda: [0.33, 0.67])
    trust_thresholds: List[float] = field(default_factory=lambda: [0.33, 0.67])
    boundary_half_width: float = 0.5
    time_gap_thresholds: List[float] = field(default_factory=lambda: [1.0, 5.0])

    # Turns per episode
    num_turns: int = 25


def load_config(path: Optional[str] = None) -> LIDConfig:
    """Load LIDConfig from a YAML file.  Falls back to defaults.yaml."""
    if path is None:
        path = str(Path(__file__).resolve().parent.parent / "configs" / "defaults.yaml")
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    cfg = LIDConfig()

    for name, params in raw.get("trait_distributions", {}).items():
        cfg.trait_dists[name] = BetaParams(**params)

    for name, params in raw.get("initial_dynamic_distributions", {}).items():
        cfg.init_dynamic_dists[name] = BetaParams(**params)

    cfg.action_coefficients = {k: list(v) for k, v in raw.get("action_coefficients", {}).items()}

    cfg.kappa_tr = dict(raw.get("kappa_tr", {}))
    cfg.beta_res = dict(raw.get("beta_res", {}))

    bg = raw.get("backfire_gate", {})
    cfg.w_ga = bg.get("w_ga", cfg.w_ga)
    cfg.w_gr = bg.get("w_gr", cfg.w_gr)
    cfg.b_bf = bg.get("b_bf", cfg.b_bf)

    cp = raw.get("coupling", {})
    for attr in [
        "c_open", "stress_to_resist", "confusion_to_arousal",
        "confusion_to_load", "patience_trust_to_load",
        "expertise_trust_to_confusion", "load_noexp_to_confusion",
        "resist_arousal_to_stress", "trust_to_stress",
    ]:
        if attr in cp:
            setattr(cfg, attr, cp[attr])

    cfg.mean_reversion_rates = dict(raw.get("mean_reversion_rates", {}))

    cfg.domain_equilibria = {
        k: dict(v) for k, v in raw.get("domain_equilibria", {}).items()
    }

    for dom, overrides in raw.get("domain_init_overrides", {}).items():
        cfg.domain_init_overrides[dom] = {
            coord: BetaParams(**params) for coord, params in overrides.items()
        }

    noise = raw.get("noise", {})
    cfg.sigma_base = noise.get("sigma_base", cfg.sigma_base)
    cfg.eta = noise.get("eta", cfg.eta)

    tg = raw.get("time_gap", {})
    cfg.tg_short_weight = tg.get("short_weight", cfg.tg_short_weight)
    cfg.tg_short_mu = tg.get("short_mu", cfg.tg_short_mu)
    cfg.tg_short_sigma = tg.get("short_sigma", cfg.tg_short_sigma)
    cfg.tg_long_weight = tg.get("long_weight", cfg.tg_long_weight)
    cfg.tg_long_mu = tg.get("long_mu", cfg.tg_long_mu)
    cfg.tg_long_sigma = tg.get("long_sigma", cfg.tg_long_sigma)
    cfg.tg_clip_min = tg.get("clip_min", cfg.tg_clip_min)
    cfg.tg_clip_max = tg.get("clip_max", cfg.tg_clip_max)

    cfg.jitter_fraction = raw.get("jitter_fraction", cfg.jitter_fraction)

    pol = raw.get("policy", {})
    cfg.rho = pol.get("rho", cfg.rho)
    cfg.beta_pi = pol.get("beta_pi", cfg.beta_pi)
    rw = pol.get("reward_weights", None)
    if rw is not None:
        cfg.reward_weights = np.array(rw, dtype=np.float64)
    cfg.n_min = pol.get("n_min", cfg.n_min)

    bn = raw.get("bins", {})
    cfg.arousal_thresholds = bn.get("arousal_thresholds", cfg.arousal_thresholds)
    cfg.resistance_thresholds = bn.get("resistance_thresholds", cfg.resistance_thresholds)
    cfg.trust_thresholds = bn.get("trust_thresholds", cfg.trust_thresholds)
    cfg.boundary_half_width = bn.get("boundary_half_width", cfg.boundary_half_width)
    cfg.time_gap_thresholds = bn.get("time_gap_thresholds", cfg.time_gap_thresholds)

    cfg.num_turns = raw.get("num_turns", cfg.num_turns)

    return cfg


def make_rng(seed: int) -> np.random.Generator:
    """Create a reproducible numpy Generator from an integer seed."""
    return np.random.default_rng(seed)


def normalize_time_gap(dt: float, dt_max: float = 20.0) -> float:
    """Normalize a raw time gap to [0, 1] via log transform."""
    return np.log1p(dt) / np.log1p(dt_max)


def sample_time_gap(rng: np.random.Generator, cfg: LIDConfig) -> float:
    """Sample a single time gap from the log-normal mixture."""
    if rng.random() < cfg.tg_short_weight:
        dt = rng.lognormal(cfg.tg_short_mu, cfg.tg_short_sigma)
    else:
        dt = rng.lognormal(cfg.tg_long_mu, cfg.tg_long_sigma)
    return float(np.clip(dt, cfg.tg_clip_min, cfg.tg_clip_max))


def resolve_device(spec: str = "auto") -> str:
    """Resolve a device spec to a concrete torch device string.

    "auto" -> "cuda" if available, else "cpu". MPS is intentionally not
    auto-selected: PyTorch's MPS backend has known load-time alignment
    bugs for the RoBERTa-base checkpoints used here, so it is opt-in
    (`--device mps`) rather than the default for Mac users.

    Any other spec (cpu, cuda, cuda:0, mps, ...) is returned unchanged.
    """
    if spec != "auto":
        return spec
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
