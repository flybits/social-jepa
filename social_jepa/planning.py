"""T3 Latent MPC: CEM planner and agent implementations.

Closed-loop MPC where agents plan with their dynamics model and select
actions to maximize cumulative reward; the environment transitions under
oracle stochastic dynamics.

Per step t:
  1. Agent plans via CEM over its dynamics model → selects a_t.
  2. Environment: Z_{t+1} = oracle_step(Z_t, a_t, Δt_t).
  3. Oracle reward: r_t = w_r^T Z_{t+1,dynamic}.
  4. Agent advances its internal state:
     - JEPA: predictor rollout s_{t+1} = P(s_t, a_t, Δt_t).
     - Oracle: observes true Z_{t+1}.

CEM budget per step: population × iterations sequence evaluations (256 × 5 =
1,280 with the T3Config defaults).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from social_jepa.dynamics import (
    EpisodeConfig,
    _build_action_coeff_matrix,
    _build_secondary_vector,
    _coupling_keys,
    compute_drift,
    get_equilibria,
    sample_jitter,
    step as oracle_step,
)
from social_jepa.policy import pi_struct
from social_jepa.utils import (
    NUM_ACTIONS,
    NUM_TRAITS,
    Domain,
    LIDConfig,
    make_rng,
    normalize_time_gap,
)

# Reward weights over (trust, resist, arousal, load, confusion, stress).
# REWARD_COOPERATIVE equals policy.reward_weights in configs/defaults.yaml.
REWARD_COOPERATIVE = np.array([1.0, -0.8, -0.2, -0.3, -0.5, -0.6])
REWARD_ADVERSARIAL = np.array([-0.5, +1.0, +0.3, +0.0, +0.0, +0.5])
REWARD_WEIGHTS = REWARD_COOPERATIVE  # default when an agent gets no reward_weights


@dataclass
class T3Config:
    """Configuration for T3 MPC evaluation."""
    horizon: int = 5            # CEM planning horizon (matches K)
    population: int = 256       # CEM population size
    elite_frac: float = 0.1    # Fraction selected as elite
    iterations: int = 5         # CEM refinement iterations
    smoothing: float = 0.1     # Blend with previous distribution
    num_steps: int = 24         # Transitions per episode (25 turns - 1)
    discount: float = 1.0       # Reward discount in planning (1.0 = undiscounted)


def make_episode_config_for_t3(
    domain: Domain,
    traits: np.ndarray,
    init_dyn: np.ndarray,
    cfg: LIDConfig,
    jitter_seed: int,
) -> EpisodeConfig:
    """Create an EpisodeConfig from a known initial state with seeded jitter.

    The initial state comes from a dataset episode, but the jittered
    coefficients are fresh draws from jitter_seed, not that episode's. All
    agents evaluated on an episode share this config, so they face the same
    dynamics. The draw order (alpha, kappa_tr, beta_res, then coupling)
    differs from make_episode_config.
    """
    rng = make_rng(jitter_seed)
    equilibria = get_equilibria(cfg, domain)
    j = cfg.jitter_fraction

    base_alpha = _build_action_coeff_matrix(cfg)
    alpha_j = 1.0 + rng.uniform(-j, j, size=base_alpha.shape)
    alpha_j[base_alpha == 0] = 1.0

    base_kappa = _build_secondary_vector(cfg.kappa_tr)
    kappa_j = 1.0 + rng.uniform(-j, j, size=base_kappa.shape)
    kappa_j[base_kappa == 0] = 1.0

    base_beta_r = _build_secondary_vector(cfg.beta_res)
    beta_j = 1.0 + rng.uniform(-j, j, size=base_beta_r.shape)
    beta_j[base_beta_r == 0] = 1.0

    jitter_mults = sample_jitter(rng, cfg)
    coupling_jittered = {}
    for key in _coupling_keys():
        coupling_jittered[key] = getattr(cfg, key) * jitter_mults[key]

    return EpisodeConfig(
        domain=domain,
        seed=jitter_seed,
        traits=traits.copy(),
        initial_dynamic=init_dyn.copy(),
        equilibria=equilibria,
        jitter_multipliers=np.array(list(jitter_mults.values())),
        action_coeff_jittered=base_alpha * alpha_j,
        kappa_tr_jittered=base_kappa * kappa_j,
        beta_res_jittered=base_beta_r * beta_j,
        coupling_jittered=coupling_jittered,
    )


class CEMPlanner:
    """Cross-entropy method for discrete action sequence optimization.

    Maintains a categorical distribution over actions at each horizon step.
    Each iteration: sample population, score, select elite, update distribution.

    Sequence evaluations per plan() call: population × iterations.
    """

    def __init__(
        self,
        score_fn: Callable,
        num_actions: int = NUM_ACTIONS,
        cfg: T3Config = None,
        rng_seed: int = 42,
    ):
        """
        Args:
            score_fn: Batched scoring function.
                Signature: (state, sequences: (N,H) int, time_gaps: (H,)) -> (N,) float
                Returns cumulative reward for each candidate action sequence.
            num_actions: Size of discrete action space.
            cfg: T3 configuration (horizon, population, etc.).
            rng_seed: Seed for CEM sampling (deterministic planning).
        """
        self.score_fn = score_fn
        self.num_actions = num_actions
        self.cfg = cfg or T3Config()
        self.rng = make_rng(rng_seed)

    def plan(
        self,
        state,
        time_gaps: np.ndarray,
    ) -> Tuple[int, float]:
        """Select best first action via CEM.

        Args:
            state: Current state (torch.Tensor for JEPA, np.ndarray for oracle).
            time_gaps: Raw time gaps for the remaining steps. The horizon is
                cut to len(time_gaps) near the end of the episode.

        Returns:
            (action, score): First action of the highest-scoring sequence
                sampled in any iteration, and that sequence's score.
        """
        H = min(self.cfg.horizon, len(time_gaps))
        N = self.cfg.population
        K_elite = max(1, int(N * self.cfg.elite_frac))
        A = self.num_actions
        alpha = self.cfg.smoothing

        probs = np.ones((H, A)) / A
        best_seq = np.zeros(H, dtype=np.int64)
        best_score = -np.inf

        for _ in range(self.cfg.iterations):
            sequences = np.zeros((N, H), dtype=np.int64)
            for h in range(H):
                sequences[:, h] = self.rng.choice(A, size=N, p=probs[h])

            scores = self.score_fn(state, sequences, time_gaps[:H])

            elite_idx = np.argsort(scores)[-K_elite:]
            elite_seqs = sequences[elite_idx]

            if scores[elite_idx[-1]] > best_score:
                best_score = float(scores[elite_idx[-1]])
                best_seq = sequences[elite_idx[-1]].copy()

            for h in range(H):
                counts = np.bincount(elite_seqs[:, h], minlength=A).astype(float)
                elite_probs = counts / counts.sum()
                probs[h] = (1.0 - alpha) * elite_probs + alpha * probs[h]
                probs[h] /= probs[h].sum()

        return int(best_seq[0]), best_score


def make_jepa_score_fn(
    predictor: torch.nn.Module,
    probe,
    reward_weights: np.ndarray,
    device: torch.device,
    discount: float = 1.0,
) -> Callable:
    """Batched CEM scoring for Social-JEPA: rollout predictor, decode via probe."""

    @torch.no_grad()
    def score_fn(
        s0: torch.Tensor,
        sequences: np.ndarray,
        time_gaps_raw: np.ndarray,
    ) -> np.ndarray:
        N, H = sequences.shape
        s = s0.unsqueeze(0).expand(N, -1).clone()
        total_reward = np.zeros(N)

        for h in range(H):
            actions = torch.tensor(sequences[:, h], device=device, dtype=torch.long)
            dt_norm = normalize_time_gap(float(time_gaps_raw[h]))
            dt = torch.full((N,), dt_norm, device=device, dtype=torch.float32)
            s = predictor(s, actions, dt)
            decoded = probe.predict(s.cpu().numpy())  # (N, NUM_DYNAMIC)
            total_reward += (discount ** h) * (decoded @ reward_weights)

        return total_reward

    return score_fn


def make_oracle_score_fn(
    ep_cfg: EpisodeConfig,
    lid_cfg: LIDConfig,
    reward_weights: np.ndarray,
    discount: float = 1.0,
) -> Callable:
    """Batched CEM scoring with the episode's true dynamics, without noise.

    Each planned step is clip(Z + drift * Δt, 0, 1); the environment adds
    process noise before clipping.
    """

    def score_fn(
        Z_dyn: np.ndarray,
        sequences: np.ndarray,
        time_gaps_raw: np.ndarray,
    ) -> np.ndarray:
        N, H = sequences.shape
        Z_batch = np.tile(Z_dyn, (N, 1))
        total_reward = np.zeros(N)

        for h in range(H):
            for i in range(N):
                drift = compute_drift(
                    Z_batch[i], ep_cfg.traits, int(sequences[i, h]),
                    ep_cfg, lid_cfg,
                )
                Z_batch[i] = np.clip(
                    Z_batch[i] + drift * time_gaps_raw[h], 0.0, 1.0,
                )
            total_reward += (discount ** h) * (Z_batch @ reward_weights)

        return total_reward

    return score_fn


class JEPACEMAgent:
    """Social-JEPA: plans in learned latent space via CEM.

    After the initial text encoding, the agent tracks its state s_t by
    predictor rollout only; it never re-encodes text.
    """
    uses_oracle = False

    def __init__(self, predictor, probe, t3_cfg, device, cem_seed=42, reward_weights=None):
        self.predictor = predictor
        self.probe = probe
        self.t3_cfg = t3_cfg
        self.device = device
        self.cem_seed = cem_seed
        self.reward_weights = reward_weights if reward_weights is not None else REWARD_WEIGHTS
        self.s = None
        self.planner = None

    def reset(self, s0: torch.Tensor, **kwargs):
        self.s = s0.clone()
        score_fn = make_jepa_score_fn(
            self.predictor, self.probe, self.reward_weights, self.device,
            discount=self.t3_cfg.discount,
        )
        self.planner = CEMPlanner(
            score_fn, cfg=self.t3_cfg, rng_seed=self.cem_seed,
        )

    def act(self, time_gaps_ahead: np.ndarray) -> int:
        action, _ = self.planner.plan(self.s, time_gaps_ahead)
        return action

    def update(self, action: int, raw_time_gap: float):
        with torch.no_grad():
            a = torch.tensor([action], device=self.device, dtype=torch.long)
            dt = torch.tensor(
                [normalize_time_gap(raw_time_gap)],
                device=self.device, dtype=torch.float32,
            )
            self.s = self.predictor(self.s.unsqueeze(0), a, dt).squeeze(0)

    def observe_oracle(self, Z_dyn: np.ndarray):
        pass  # JEPA agent does not use oracle state


class OracleCEMAgent:
    """Oracle CEM: plans with true dynamics from oracle Z_t.

    This is the T3 ceiling (NI = 1). It observes the true state and plans
    with the episode's true (jittered) dynamics equations, without noise.
    """
    uses_oracle = True

    def __init__(self, lid_cfg, t3_cfg, cem_seed=42, reward_weights=None):
        self.lid_cfg = lid_cfg
        self.t3_cfg = t3_cfg
        self.cem_seed = cem_seed
        self.reward_weights = reward_weights if reward_weights is not None else REWARD_WEIGHTS
        self.Z_dyn = None
        self.ep_cfg = None
        self.planner = None

    def reset(self, Z_dyn: np.ndarray, ep_cfg: EpisodeConfig, **kwargs):
        self.Z_dyn = Z_dyn.copy()
        self.ep_cfg = ep_cfg
        score_fn = make_oracle_score_fn(
            ep_cfg, self.lid_cfg, self.reward_weights,
            discount=self.t3_cfg.discount,
        )
        self.planner = CEMPlanner(
            score_fn, cfg=self.t3_cfg, rng_seed=self.cem_seed,
        )

    def act(self, time_gaps_ahead: np.ndarray) -> int:
        action, _ = self.planner.plan(self.Z_dyn, time_gaps_ahead)
        return action

    def update(self, action: int, raw_time_gap: float):
        pass

    def observe_oracle(self, Z_dyn: np.ndarray):
        self.Z_dyn = Z_dyn.copy()
        # Rebuilding the planner resets its RNG to cem_seed every step; the
        # JEPA agent's planner RNG keeps advancing through the episode.
        score_fn = make_oracle_score_fn(
            self.ep_cfg, self.lid_cfg, self.reward_weights,
            discount=self.t3_cfg.discount,
        )
        self.planner = CEMPlanner(
            score_fn, cfg=self.t3_cfg, rng_seed=self.cem_seed,
        )


class BehaviorPolicyAgent:
    """Myopic oracle-state policy: pi_struct, softmax over action utilities.

    Uses the structured component of the data-generation policy π_b, without
    its exploration component. It observes the true Z_t but looks only one
    step ahead: each action is scored by the reward of the noise-free next
    state at Δt = 1 (no CEM horizon).
    """
    uses_oracle = True

    def __init__(self, lid_cfg, rng_seed=42):
        self.lid_cfg = lid_cfg
        self.rng = make_rng(rng_seed)
        self.Z_dyn = None
        self.ep_cfg = None

    def reset(self, Z_dyn: np.ndarray, ep_cfg: EpisodeConfig, **kwargs):
        self.Z_dyn = Z_dyn.copy()
        self.ep_cfg = ep_cfg

    def act(self, time_gaps_ahead: np.ndarray) -> int:
        probs = pi_struct(
            self.Z_dyn, self.ep_cfg.traits, self.ep_cfg, self.lid_cfg,
        )
        return int(self.rng.choice(NUM_ACTIONS, p=probs))

    def update(self, action: int, raw_time_gap: float):
        pass

    def observe_oracle(self, Z_dyn: np.ndarray):
        self.Z_dyn = Z_dyn.copy()


class RandomAgent:
    """Uniform random policy: the T3 floor (NI = 0)."""
    uses_oracle = False

    def __init__(self, rng_seed=42):
        self.rng = make_rng(rng_seed)

    def reset(self, **kwargs):
        pass

    def act(self, time_gaps_ahead: np.ndarray) -> int:
        return int(self.rng.integers(NUM_ACTIONS))

    def update(self, action: int, raw_time_gap: float):
        pass

    def observe_oracle(self, Z_dyn: np.ndarray):
        pass


@dataclass
class T3EpisodeResult:
    """Results from one T3 episode for one agent."""
    cumulative_return: float = 0.0
    per_step_returns: List[float] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    planning_time_s: float = 0.0


def run_t3_episode(
    agent,
    initial_Z: np.ndarray,
    initial_s: Optional[torch.Tensor],
    ep_cfg: EpisodeConfig,
    lid_cfg: LIDConfig,
    time_gaps: np.ndarray,
    noise_seed: int,
    num_steps: int = 24,
    reward_weights: Optional[np.ndarray] = None,
) -> T3EpisodeResult:
    """Run one closed-loop T3 episode.

    Environment transitions use oracle stochastic dynamics. The agent plans
    and selects actions; reward is computed on the true oracle Z.

    Args:
        agent: Agent with reset/act/update/observe_oracle methods.
        initial_Z: (9,) full oracle state [traits(3) + dynamic(6)].
        initial_s: (d_s,) JEPA embedding of H_1 (None for oracle agents).
        ep_cfg: EpisodeConfig (jittered coefficients, equilibria).
        lid_cfg: Global LID-Bench config.
        time_gaps: (num_steps,) pre-sampled raw time gaps.
        noise_seed: Seed for environment stochastic noise.
        num_steps: Number of transitions.
        reward_weights: (6,) reward weights w_r (default REWARD_WEIGHTS).
    """
    result = T3EpisodeResult()
    traits = initial_Z[:NUM_TRAITS]
    Z_dyn = initial_Z[NUM_TRAITS:].copy()
    noise_rng = make_rng(noise_seed)

    if agent.uses_oracle:
        agent.reset(Z_dyn=Z_dyn, ep_cfg=ep_cfg)
    else:
        agent.reset(s0=initial_s)

    total_planning_time = 0.0

    for t in range(num_steps):
        remaining_tg = time_gaps[t:]
        t0 = time.perf_counter()
        action = agent.act(remaining_tg)
        total_planning_time += time.perf_counter() - t0
        result.actions.append(action)

        Z_dyn_new, _ = oracle_step(
            Z_dyn, traits, action, time_gaps[t], ep_cfg, lid_cfg, rng=noise_rng,
        )
        Z_dyn = Z_dyn_new

        rw = reward_weights if reward_weights is not None else REWARD_WEIGHTS
        r = float(Z_dyn @ rw)
        result.per_step_returns.append(r)

        if agent.uses_oracle:
            agent.observe_oracle(Z_dyn)
        else:
            agent.update(action, time_gaps[t])

    result.cumulative_return = sum(result.per_step_returns)
    result.planning_time_s = total_planning_time
    return result
