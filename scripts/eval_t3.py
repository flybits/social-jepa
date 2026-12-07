#!/usr/bin/env python
r"""T3 Latent MPC evaluation.

Evaluates closed-loop planning: agents plan via CEM using their dynamics model
and select actions to maximize cumulative reward. The environment transitions
using oracle stochastic dynamics; reward is scored on true latent state.

Agents:
  - Social-JEPA CEM:  Plans in the latent space of --checkpoint (a Social-JEPA,
                      Finetuned-Rep or ReconWM checkpoint).
  - Oracle CEM:       Plans with true dynamics + oracle Z_t (ceiling).
  - Behavior Policy:  Myopic oracle-state softmax.
  - Random:           Uniform action selection (floor).

Usage:
    PYTHONHASHSEED=0 python scripts/eval_t3.py --data-dir data/lid1k_v1 --device cuda \
        --checkpoint path/to/social_jepa_best_encoding_r2.pt --alpha 100

    # One run per seed and reward; --run-tag goes into the output filename:
    PYTHONHASHSEED=0 python scripts/eval_t3.py --data-dir data/lid1k_v1 --device cuda \
        --checkpoint path/to/seed42/social_jepa_best_encoding_r2.pt --alpha 100 \
        --reward adversarial --run-tag seed42

Metrics reported:
  - Cumulative return
  - Normalized improvement:  (R_method - R_random) / (R_oracle - R_random)
  - Per-domain breakdown
  - Action entropy
  - Wall-clock planning time per episode
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.dataset import (
    LIDDataset,
    lid_collate_fn,
    _build_history_text,
    truncate_history,
)
from social_jepa.planning import (
    REWARD_COOPERATIVE,
    REWARD_ADVERSARIAL,
    BehaviorPolicyAgent,
    JEPACEMAgent,
    OracleCEMAgent,
    RandomAgent,
    T3Config,
    make_episode_config_for_t3,
    run_t3_episode,
)
from social_jepa.model import SocialJEPA
from social_jepa.utils import (
    ACTION_NAMES,
    DOMAIN_NAMES,
    DYNAMIC_NAMES,
    NUM_ACTIONS,
    NUM_DYNAMIC,
    NUM_TRAITS,
    Domain,
    load_config,
    make_rng,
    resolve_device,
    sample_time_gap,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_t3")


def load_model_from_checkpoint(ckpt_path: Path, device: str) -> SocialJEPA:
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    proj_weight = model_state["encoder.projection.weight"]
    d_s = proj_weight.shape[0]
    model = SocialJEPA(backbone_name="roberta-base", d_s=d_s)
    model.load_state_dict(model_state, strict=False)
    model = model.to(device)
    model.eval()
    logger.info(f"Loaded model (d_s={d_s}) from {ckpt_path}")
    return model


def train_probe(model, train_loader, device, alpha):
    """Train Ridge probe: encoder embeddings → oracle Z (dynamic coords only)."""
    all_emb, all_Z = [], []
    with torch.no_grad():
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            s = model.encoder(ids[:, 0], mask[:, 0], corrupt=False)
            all_emb.append(s.cpu().numpy())
            all_Z.append(
                batch["oracle_Z"][:, 0, NUM_TRAITS:NUM_TRAITS + NUM_DYNAMIC].numpy()
            )
    emb = np.concatenate(all_emb)
    Z = np.concatenate(all_Z)
    probe = Ridge(alpha=alpha)
    probe.fit(emb, Z)
    logger.info(f"Probe trained (alpha={alpha}): {emb.shape[0]} samples, d_s={emb.shape[1]}")
    return probe


def select_eval_episodes(
    observed_df: pd.DataFrame,
    split: str = "id_test",
    episodes_per_domain: int = 10,
    selection_seed: int = 2026,
) -> pd.DataFrame:
    """Select balanced evaluation episodes (stratified by domain).

    Returns all rows (every turn) of the selected episodes in the split.
    """
    split_df = observed_df[observed_df["split_id"] == split].copy()
    rng = make_rng(selection_seed)

    selected_ids = []
    for domain_name in DOMAIN_NAMES:
        domain_eps = split_df[split_df["domain"] == domain_name]["episode_id"].unique()
        if len(domain_eps) > episodes_per_domain:
            chosen = rng.choice(domain_eps, size=episodes_per_domain, replace=False)
        else:
            chosen = domain_eps
        selected_ids.extend(chosen)

    logger.info(
        f"Selected {len(selected_ids)} episodes from {split} "
        f"({episodes_per_domain}/domain × {len(DOMAIN_NAMES)} domains)"
    )
    return split_df[split_df["episode_id"].isin(selected_ids)]


def encode_initial_histories(
    model: SocialJEPA,
    episodes_df: pd.DataFrame,
    tokenizer,
    device: str,
) -> dict:
    """Encode H_1 for each episode → initial JEPA embedding s_0.

    Returns: {episode_id: torch.Tensor of shape (d_s,)}
    """
    dev = torch.device(device)
    embeddings = {}

    for ep_id, group in episodes_df.groupby("episode_id"):
        group = group.sort_values("t")
        user_responses = group["user_response"].tolist()
        agent_utterances = group["agent_utterance"].tolist()

        # H_1 as built in training: row 0's user response, then row 0's agent
        # utterance (the one that user response replies to).
        h1_text = _build_history_text(agent_utterances, user_responses, 1)
        if not h1_text.strip():
            logger.warning(f"Empty H_1 for episode {ep_id}, skipping")
            continue

        token_ids = tokenizer.encode(h1_text, add_special_tokens=True)
        token_ids = truncate_history(token_ids, k_init=128, k_recent=384)
        max_len = 512
        pad_len = max(0, max_len - len(token_ids))
        padded = token_ids + [tokenizer.pad_token_id] * pad_len
        attn = [1] * len(token_ids) + [0] * pad_len
        padded = padded[:max_len]
        attn = attn[:max_len]

        input_ids = torch.tensor([padded], dtype=torch.long, device=dev)
        attention_mask = torch.tensor([attn], dtype=torch.long, device=dev)

        with torch.no_grad():
            s0 = model.encoder(input_ids, attention_mask, corrupt=False).squeeze(0)

        embeddings[ep_id] = s0

    logger.info(f"Encoded H_1 for {len(embeddings)} episodes")
    return embeddings


def extract_episode_data(episodes_df: pd.DataFrame) -> dict:
    """Extract per-episode initial states and domain from parquet.

    Returns: {episode_id: {"Z_0": (9,), "domain": Domain, "domain_name": str}}
    """
    data = {}
    coord_names = ["openness", "patience", "expertise"] + DYNAMIC_NAMES

    for ep_id, group in episodes_df.groupby("episode_id"):
        group = group.sort_values("t")
        first_row = group.iloc[0]

        Z_0 = np.zeros(9)
        for k, cname in enumerate(coord_names):
            col = f"Z_t_{cname}"
            if col in first_row.index:
                Z_0[k] = float(first_row[col])

        domain_name = first_row["domain"]
        domain = Domain[domain_name] if domain_name in Domain.__members__ else Domain.Tutoring

        data[ep_id] = {
            "Z_0": Z_0,
            "domain": domain,
            "domain_name": domain_name,
        }

    return data


def action_entropy(actions: list) -> float:
    """Compute entropy of the action distribution (bits)."""
    counts = np.bincount(actions, minlength=NUM_ACTIONS).astype(float)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -float(np.sum(probs * np.log2(probs)))


def compute_metrics(
    results: dict,
    domain_names: dict,
) -> dict:
    """Aggregate T3 results across episodes.

    Args:
        results: {agent_name: {episode_id: T3EpisodeResult}}
        domain_names: {episode_id: domain_name}
    """
    metrics = {}
    for agent_name, ep_results in results.items():
        returns = [r.cumulative_return for r in ep_results.values()]
        all_actions = []
        per_domain = defaultdict(list)
        planning_times = []

        for ep_id, r in ep_results.items():
            all_actions.extend(r.actions)
            per_domain[domain_names[ep_id]].append(r.cumulative_return)
            planning_times.append(r.planning_time_s)

        metrics[agent_name] = {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "median_return": float(np.median(returns)),
            "per_domain": {
                d: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
                for d, v in per_domain.items()
            },
            "action_entropy_bits": action_entropy(all_actions),
            "action_distribution": {
                ACTION_NAMES[i]: int(c)
                for i, c in enumerate(
                    np.bincount(all_actions, minlength=NUM_ACTIONS)
                )
            },
            "mean_planning_time_s": float(np.mean(planning_times)),
            "n_episodes": len(returns),
        }

    # Normalized improvement: (method - random) / (oracle - random)
    if "random" in metrics and "oracle_cem" in metrics:
        r_random = metrics["random"]["mean_return"]
        r_oracle = metrics["oracle_cem"]["mean_return"]
        denom = r_oracle - r_random if abs(r_oracle - r_random) > 1e-8 else 1.0
        for name in metrics:
            r_method = metrics[name]["mean_return"]
            metrics[name]["normalized_improvement"] = float(
                (r_method - r_random) / denom
            )

    return metrics


def main():
    parser = argparse.ArgumentParser(description="T3 Latent MPC evaluation")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--checkpoint", required=True,
                        help="Social-JEPA, Finetuned-Rep or ReconWM checkpoint")
    parser.add_argument("--alpha", type=float, default=100.0,
                        help="Ridge probe alpha (default: 100)")
    parser.add_argument("--split", default="id_test")
    parser.add_argument("--episodes-per-domain", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=5,
                        help="CEM planning horizon")
    parser.add_argument("--population", type=int, default=256,
                        help="CEM population size")
    parser.add_argument("--cem-iterations", type=int, default=5)
    parser.add_argument("--run-tag", default="",
                        help="Tag for output file naming")
    parser.add_argument("--reward", default="cooperative",
                        choices=["cooperative", "adversarial"],
                        help="Preset reward function")
    parser.add_argument("--reward-weights", type=str, default=None,
                        help="Custom reward weights as 6 comma-separated floats. "
                             "Overrides --reward.")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    data_dir = Path(args.data_dir)
    dev = args.device
    if args.reward_weights is not None:
        reward_weights = np.array([float(x) for x in args.reward_weights.split(",")])
        assert len(reward_weights) == 6, (
            f"Expected 6 reward dims, got {len(reward_weights)}"
        )
        reward_label = "custom"
    else:
        reward_weights = REWARD_COOPERATIVE if args.reward == "cooperative" else REWARD_ADVERSARIAL
        reward_label = args.reward
    logger.info(f"Reward function: {reward_label} -> {reward_weights}")
    t3_cfg = T3Config(
        horizon=args.horizon,
        population=args.population,
        iterations=args.cem_iterations,
    )

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    model = load_model_from_checkpoint(ckpt_path, dev)

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    train_ds = LIDDataset.from_parquet(
        data_dir / "lid1k_observed.parquet", tokenizer, K=args.K,
        split_filter="id_train", include_oracle=True,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lid_collate_fn, num_workers=0,
    )
    logger.info(f"Train windows: {len(train_ds)}")

    probe = train_probe(model, train_loader, dev, args.alpha)

    observed_df = pd.read_parquet(data_dir / "lid1k_observed.parquet")
    eval_df = select_eval_episodes(
        observed_df, split=args.split,
        episodes_per_domain=args.episodes_per_domain,
    )

    ep_data = extract_episode_data(eval_df)
    s0_map = encode_initial_histories(model, eval_df, tokenizer, dev)

    lid_cfg = load_config()

    agents = {
        "social_jepa_cem": JEPACEMAgent(
            model.predictor, probe, t3_cfg, torch.device(dev), cem_seed=42,
            reward_weights=reward_weights,
        ),
        "random": RandomAgent(rng_seed=42),
        "behavior_policy": BehaviorPolicyAgent(lid_cfg, rng_seed=42),
        "oracle_cem": OracleCEMAgent(lid_cfg, t3_cfg, cem_seed=42,
                                     reward_weights=reward_weights),
    }

    all_results = {name: {} for name in agents}
    domain_names = {ep_id: d["domain_name"] for ep_id, d in ep_data.items()}

    episode_ids = sorted(ep_data.keys())
    logger.info(f"\nRunning T3 evaluation: {len(episode_ids)} episodes × {len(agents)} agents")
    logger.info(f"CEM config: horizon={t3_cfg.horizon}, pop={t3_cfg.population}, "
                f"iter={t3_cfg.iterations}, total_evals={t3_cfg.population * t3_cfg.iterations}")

    t_start_all = time.perf_counter()

    for ep_idx, ep_id in enumerate(episode_ids):
        if ep_id not in ep_data or ep_id not in s0_map:
            logger.warning(f"Skipping episode {ep_id}: missing data or encoding")
            continue

        Z_0 = ep_data[ep_id]["Z_0"]
        domain = ep_data[ep_id]["domain"]
        s0 = s0_map[ep_id]

        # EpisodeConfig jitter seed. hash() of a str is stable within a run but
        # differs across processes unless PYTHONHASHSEED is set.
        jitter_seed = hash(ep_id) % (2**31)
        ep_cfg = make_episode_config_for_t3(
            domain, Z_0[:NUM_TRAITS], Z_0[NUM_TRAITS:], lid_cfg, jitter_seed,
        )

        # Pre-sample time gaps (shared across all agents for this episode)
        tg_rng = make_rng(jitter_seed + 777)
        time_gaps = np.array([sample_time_gap(tg_rng, lid_cfg) for _ in range(t3_cfg.num_steps)])

        for agent_name, agent in agents.items():
            # Per-agent noise seed for this episode; hash(agent_name) has the
            # same PYTHONHASHSEED caveat as jitter_seed.
            noise_seed = jitter_seed + hash(agent_name) % (2**20)

            result = run_t3_episode(
                agent=agent,
                initial_Z=Z_0,
                initial_s=s0 if not agent.uses_oracle else None,
                ep_cfg=ep_cfg,
                lid_cfg=lid_cfg,
                time_gaps=time_gaps,
                noise_seed=noise_seed,
                num_steps=t3_cfg.num_steps,
                reward_weights=reward_weights,
            )
            all_results[agent_name][ep_id] = result

        if (ep_idx + 1) % 5 == 0 or ep_idx == 0:
            elapsed = time.perf_counter() - t_start_all
            logger.info(
                f"  Episode {ep_idx + 1}/{len(episode_ids)} "
                f"({elapsed:.1f}s elapsed)"
            )
            for name in agents:
                if ep_id in all_results[name]:
                    r = all_results[name][ep_id].cumulative_return
                    logger.info(f"    {name:>20s}: return={r:+.3f}")

    total_elapsed = time.perf_counter() - t_start_all
    logger.info(f"\nTotal evaluation time: {total_elapsed:.1f}s")

    metrics = compute_metrics(all_results, domain_names)

    tag = f"_{args.run_tag}" if args.run_tag else ""
    reward_suffix = f"_{reward_label}"
    out = {
        "metadata": {
            "checkpoint": str(ckpt_path),
            "alpha": args.alpha,
            "reward": reward_label,
            "reward_weights": reward_weights.tolist(),
            "split": args.split,
            "t3_config": {
                "horizon": t3_cfg.horizon,
                "population": t3_cfg.population,
                "iterations": t3_cfg.iterations,
                "smoothing": t3_cfg.smoothing,
                "num_steps": t3_cfg.num_steps,
                "total_evals_per_step": t3_cfg.population * t3_cfg.iterations,
            },
            "n_episodes": len(episode_ids),
            "episodes_per_domain": args.episodes_per_domain,
            "total_time_s": total_elapsed,
        },
        "metrics": metrics,
    }

    out_path = data_dir / f"t3_results{tag}{reward_suffix}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    logger.info(f"Saved results to {out_path}")

    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_dir = data_dir / "runs" / f"{ts}_t3{tag}{reward_suffix}"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_path = ts_dir / f"t3_results{tag}.json"
    with open(ts_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    logger.info(f"Timestamped copy: {ts_path}")

    print("\n" + "=" * 70)
    print("  T3 LATENT MPC EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  Episodes: {len(episode_ids)} ({args.episodes_per_domain}/domain)")
    print(f"  CEM: pop={t3_cfg.population}, iter={t3_cfg.iterations}, "
          f"H={t3_cfg.horizon}, budget={t3_cfg.population * t3_cfg.iterations}")
    print(f"  Probe alpha: {args.alpha}")
    print()

    sorted_agents = sorted(metrics.keys(), key=lambda n: metrics[n]["mean_return"], reverse=True)
    print(f"  {'Agent':>22s}  {'Return':>10s}  {'±std':>8s}  {'Norm.Imp':>10s}  "
          f"{'Entropy':>8s}  {'Plan(s)':>8s}")
    print("  " + "-" * 74)
    for name in sorted_agents:
        m = metrics[name]
        norm_imp = m.get("normalized_improvement", float("nan"))
        print(f"  {name:>22s}  {m['mean_return']:+10.3f}  {m['std_return']:8.3f}  "
              f"{norm_imp:10.3f}  {m['action_entropy_bits']:8.2f}  "
              f"{m['mean_planning_time_s']:8.3f}")

    print()
    print("  Per-domain mean return:")
    header = f"  {'Agent':>22s}"
    for d in DOMAIN_NAMES:
        header += f"  {d[:8]:>10s}"
    print(header)
    print("  " + "-" * (24 + 12 * len(DOMAIN_NAMES)))
    for name in sorted_agents:
        row = f"  {name:>22s}"
        for d in DOMAIN_NAMES:
            if d in metrics[name]["per_domain"]:
                row += f"  {metrics[name]['per_domain'][d]['mean']:+10.3f}"
            else:
                row += f"  {'---':>10s}"
        print(row)

    print("=" * 70)


if __name__ == "__main__":
    main()
