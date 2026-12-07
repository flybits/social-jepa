"""LID-Bench dataset I/O: Parquet serialization, split manifest, and
counterfactual oracle.

Three Parquet files per dataset: ``lid1k_observed`` (rendered episodes,
all splits; also carries ``Z_t_*`` / ``Z_tp1_*`` for every row, read by
the probes and oracle controls), ``lid1k_oracle_eval`` (oracle Z, eval
splits only), ``lid1k_counterfactual_eval`` (T2 Monte Carlo counterfactual
oracle, eval splits only).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from social_jepa.utils import (
    Action,
    ACTION_NAMES,
    Domain,
    DYNAMIC_NAMES,
    DYN_AROUSAL,
    LATENT_DIM,
    NUM_DYNAMIC,
    NUM_TRAITS,
    TRAIT_NAMES,
    LIDConfig,
    make_rng,
)
from social_jepa.dynamics import (
    Trajectory,
    sample_noise,
    step,
)

logger = logging.getLogger("social_jepa.data")


@dataclass
class RenderedEpisode:
    """A trajectory with rendered text attached."""
    episode_id: str
    domain: Domain
    seed: int
    split_id: str
    trajectory: Trajectory
    user_responses: List[str]
    agent_utterances: List[str]
    template_family: int
    pair_id: Optional[int] = None
    ood_mechanism: Optional[str] = None


def episodes_to_rows(episodes: List[RenderedEpisode]) -> List[Dict[str, Any]]:
    """Flatten episodes into per-step rows for Parquet serialization."""
    rows = []
    for ep in episodes:
        traj = ep.trajectory
        T = len(ep.user_responses)
        for t in range(T):
            row = {
                "episode_id": ep.episode_id,
                "domain": ep.domain.name,
                "seed": ep.seed,
                "split_id": ep.split_id,
                "t": t,
                "action_id": int(traj.actions[t]),
                "action_name": ACTION_NAMES[int(traj.actions[t])],
                "delta_t": float(traj.time_gaps[t]),
                "user_response": ep.user_responses[t],
                "agent_utterance": ep.agent_utterances[t],
                "template_family": ep.template_family,
            }
            if ep.pair_id is not None:
                row["pair_id"] = ep.pair_id
            if ep.ood_mechanism is not None:
                row["ood_mechanism"] = ep.ood_mechanism

            for k in range(LATENT_DIM):
                coord_name = (TRAIT_NAMES + DYNAMIC_NAMES)[k]
                row[f"Z_t_{coord_name}"] = float(traj.Z[t, k])
                row[f"Z_tp1_{coord_name}"] = float(traj.Z[t + 1, k])

            rows.append(row)
    return rows


def save_parquet(episodes: List[RenderedEpisode], path: str | Path) -> None:
    """Serialize rendered episodes to Parquet."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required. pip install pandas pyarrow")

    rows = episodes_to_rows(episodes)
    df = pd.DataFrame(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info(f"Saved {len(episodes)} episodes ({len(rows)} rows) to {path}")


def make_split_manifest(
    episodes: List[RenderedEpisode],
    cfg: LIDConfig,
    generator_commit: str = "unknown",
) -> Dict[str, Any]:
    """Create the split_manifest.json for the dataset."""
    manifest: Dict[str, Any] = {
        "version": "1.0",
        "generator_commit": generator_commit,
        "num_episodes": len(episodes),
        "num_transitions": sum(len(ep.user_responses) for ep in episodes),
        "splits": {},
        "paired_seeds": {},
        "ood_parameters": {},
    }

    for ep in episodes:
        sid = ep.split_id
        if sid not in manifest["splits"]:
            manifest["splits"][sid] = []
        manifest["splits"][sid].append(ep.episode_id)

        if ep.pair_id is not None:
            key = str(ep.pair_id)
            if key not in manifest["paired_seeds"]:
                manifest["paired_seeds"][key] = {}
            mechanism = ep.ood_mechanism or "id"
            manifest["paired_seeds"][key][mechanism] = ep.episode_id

    manifest["config_summary"] = {
        "num_turns": cfg.num_turns,
        "b_bf": cfg.b_bf,
        "sigma_base": cfg.sigma_base,
        "rho": cfg.rho,
        "beta_pi": cfg.beta_pi,
    }

    return manifest


def save_manifest(manifest: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Saved manifest to {path}")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_counterfactual_oracle(
    trajectory: Trajectory,
    cfg: LIDConfig,
    eval_turns: Optional[List[int]] = None,
    M: int = 1000,
    mc_seed: int = 0,
) -> Dict[str, Any]:
    """Compute expected next-states for all actions at fixed (Z_t, delta_t).

    For each evaluation turn, estimate the mean and standard deviation of
    the dynamic coordinates of Z_{t+1}(a) for every action a from M Monte
    Carlo noise samples.

    Parameters
    ----------
    trajectory : the episode trajectory
    cfg : LID-Bench config
    eval_turns : which turns to evaluate; turns >= cfg.num_turns are
        skipped. The default takes every fifth turn (5, 10, ...) plus up
        to 11 turns drawn without replacement from the rest of
        [0, num_turns). With num_turns = 25 that is turns 5, 10, 15 and
        20 plus 11 random turns, 15 in all.
    M : number of MC samples
    mc_seed : base seed for MC noise sampling and for drawing the
        default random turns

    Returns
    -------
    Dict with keys episode_seed, domain (name) and eval_points, a list of
    dicts with keys t, z_t (full latent, LATENT_DIM), delta_t,
    z_next_mean_all_actions and z_next_std_all_actions (each
    NUM_ACTIONS x NUM_DYNAMIC) and mc_samples (= M).
    """
    ep = trajectory.episode_config
    T = cfg.num_turns

    if eval_turns is None:
        fixed = list(range(5, T, 5))
        rest = [t for t in range(T) if t not in fixed]
        rng_turns = make_rng(mc_seed + 777)
        random_turns = sorted(rng_turns.choice(
            rest, size=min(11, len(rest)), replace=False,
        ).tolist())
        eval_turns = sorted(set(fixed + random_turns))

    eval_points = []
    for t in eval_turns:
        if t >= T:
            continue
        z_t = trajectory.Z[t].copy()
        dynamic = z_t[NUM_TRAITS:]
        traits = z_t[:NUM_TRAITS]
        delta_t = float(trajectory.time_gaps[t])

        z_next_mean = np.zeros((len(Action), NUM_DYNAMIC))
        z_next_sq = np.zeros((len(Action), NUM_DYNAMIC))

        for a in Action:
            mc_rng = make_rng(mc_seed + t * 1000 + int(a))
            for m in range(M):
                noise = sample_noise(dynamic[DYN_AROUSAL], mc_rng, cfg)
                new_dyn, _ = step(
                    dynamic, traits, int(a), delta_t, ep, cfg, noise=noise,
                )
                z_next_mean[int(a)] += new_dyn
                z_next_sq[int(a)] += new_dyn ** 2

            z_next_mean[int(a)] /= M
            z_next_sq[int(a)] /= M

        z_next_std = np.sqrt(np.maximum(z_next_sq - z_next_mean ** 2, 0.0))

        eval_points.append({
            "t": t,
            "z_t": z_t.tolist(),
            "delta_t": delta_t,
            "z_next_mean_all_actions": z_next_mean.tolist(),
            "z_next_std_all_actions": z_next_std.tolist(),
            "mc_samples": M,
        })

    return {
        "episode_seed": ep.seed,
        "domain": ep.domain.name,
        "eval_points": eval_points,
    }


def oracle_eval_rows(episodes: List[RenderedEpisode]) -> List[Dict[str, Any]]:
    """Flatten eval episodes into per-step rows containing only oracle Z columns."""
    rows = []
    for ep in episodes:
        if "train" in ep.split_id.lower():
            continue
        traj = ep.trajectory
        T = len(ep.user_responses)
        for t in range(T):
            row = {
                "episode_id": ep.episode_id,
                "domain": ep.domain.name,
                "split_id": ep.split_id,
                "t": t,
            }
            for k in range(LATENT_DIM):
                coord_name = (TRAIT_NAMES + DYNAMIC_NAMES)[k]
                row[f"Z_t_{coord_name}"] = float(traj.Z[t, k])
                row[f"Z_tp1_{coord_name}"] = float(traj.Z[t + 1, k])
            rows.append(row)
    return rows


def save_oracle_eval(episodes: List[RenderedEpisode], path: str | Path) -> None:
    """Save oracle Z_t, Z_{t+1} for eval-only episodes to Parquet."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required. pip install pandas pyarrow")

    rows = oracle_eval_rows(episodes)
    if not rows:
        logger.warning("No eval episodes found; skipping oracle eval output")
        return
    df = pd.DataFrame(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    n_eps = len({r["episode_id"] for r in rows})
    logger.info(f"Saved oracle eval: {n_eps} episodes ({len(rows)} rows) to {path}")


def counterfactual_eval_rows(
    episodes: List[RenderedEpisode],
    cfg: LIDConfig,
    M: int = 1000,
) -> List[Dict[str, Any]]:
    """Compute counterfactual oracle for eval episodes and flatten to rows."""
    rows = []
    for ep in episodes:
        if "train" in ep.split_id.lower():
            continue
        cf = compute_counterfactual_oracle(ep.trajectory, cfg, M=M, mc_seed=ep.seed)
        for pt in cf["eval_points"]:
            row: Dict[str, Any] = {
                "episode_id": ep.episode_id,
                "domain": ep.domain.name,
                "split_id": ep.split_id,
                "t": pt["t"],
                "delta_t": pt["delta_t"],
                "mc_samples": pt["mc_samples"],
            }
            z_t = pt["z_t"]
            for k in range(LATENT_DIM):
                coord_name = (TRAIT_NAMES + DYNAMIC_NAMES)[k]
                row[f"Z_t_{coord_name}"] = z_t[k]

            means = pt["z_next_mean_all_actions"]
            stds = pt["z_next_std_all_actions"]
            for a_idx, a_name in enumerate(ACTION_NAMES):
                for j, dname in enumerate(DYNAMIC_NAMES):
                    row[f"z_next_mean_{a_name}_{dname}"] = means[a_idx][j]
                    row[f"z_next_std_{a_name}_{dname}"] = stds[a_idx][j]
            rows.append(row)
    return rows


def save_counterfactual_eval(
    episodes: List[RenderedEpisode],
    cfg: LIDConfig,
    path: str | Path,
    M: int = 1000,
) -> None:
    """Compute and save counterfactual oracle for eval episodes to Parquet."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required. pip install pandas pyarrow")

    rows = counterfactual_eval_rows(episodes, cfg, M=M)
    if not rows:
        logger.warning("No eval episodes found; skipping counterfactual eval output")
        return
    df = pd.DataFrame(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    n_eps = len({r["episode_id"] for r in rows})
    logger.info(
        f"Saved counterfactual eval: {n_eps} episodes ({len(rows)} rows) to {path}"
    )
