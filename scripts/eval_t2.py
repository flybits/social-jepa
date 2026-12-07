#!/usr/bin/env python
r"""Evaluate T2 counterfactual action-effect prediction for Social-JEPA.

For each evaluation state, applies the JEPA predictor once under each of the
8 actions, decodes predicted embeddings via a Ridge probe, and compares
predicted Δz against oracle counterfactual effects from MC sampling.

Metrics: sign accuracy, rank correlation (Spearman), boundary-stratified sign accuracy.

Usage:
    python scripts/eval_t2.py --data-dir data/lid1k_v1 --device cuda --seed 42 --split id_test \
        --checkpoint path/to/social_jepa_best_encoding_r2.pt

    # Auto-discover <data-dir>/runs/*seed42*/checkpoints/ds64_frozenenc/social_jepa_best_encoding_r2.pt:
    python scripts/eval_t2.py --data-dir data/lid1k_v1 --device cuda --seed 42 --split id_test \
        --alpha 100
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from glob import glob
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

from social_jepa.dataset import LIDDataset, lid_collate_fn, truncate_history
from social_jepa.evaluation import evaluate_t2
from social_jepa.model import SocialJEPA
from social_jepa.utils import (
    ACTION_NAMES,
    DYNAMIC_NAMES,
    NUM_ACTIONS,
    NUM_DYNAMIC,
    NUM_TRAITS,
    normalize_time_gap,
    resolve_device,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_t2")

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def load_model_from_checkpoint(ckpt_path: Path, device: str) -> SocialJEPA:
    """Load a SocialJEPA model, inferring d_s from the state dict."""
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(raw, dict) and "model" in raw:
        model_state = raw["model"]
    else:
        model_state = raw

    proj_weight = model_state["encoder.projection.weight"]
    d_s = proj_weight.shape[0]

    model = SocialJEPA(backbone_name="roberta-base", d_s=d_s)
    model.load_state_dict(model_state, strict=False)
    model = model.to(device)
    model.eval()
    logger.info(f"Loaded model (d_s={d_s}) from {ckpt_path}")
    return model


def train_probe(model, train_loader, device, alpha):
    """Train Ridge probe on train-split encoder embeddings → oracle Z (dynamic coords only)."""
    all_emb, all_Z = [], []
    with torch.no_grad():
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            s = model.encoder(ids[:, 0], mask[:, 0], corrupt=False)
            all_emb.append(s.cpu().numpy())
            all_Z.append(batch["oracle_Z"][:, 0, NUM_TRAITS:NUM_TRAITS + NUM_DYNAMIC].numpy())

    emb = np.concatenate(all_emb)
    Z = np.concatenate(all_Z)
    probe = Ridge(alpha=alpha)
    probe.fit(emb, Z)
    logger.info(f"Trained Ridge probe (alpha={alpha}): {emb.shape[0]} samples, d_s={emb.shape[1]}")
    return probe


def _build_history_text(agent_utterances, user_responses, up_to_t):
    """Copy of social_jepa.dataset._build_history_text.

    For each of the first up_to_t rows: the row's user response, then the
    row's agent utterance.
    """
    parts = []
    for i in range(up_to_t):
        parts.append(user_responses[i])
        if i < len(agent_utterances):
            parts.append(agent_utterances[i])
    return " ".join(parts)


def _tokenize_history(text, tokenizer, k_init=128, k_recent=384):
    """Tokenize and truncate history text, matching dataset preprocessing."""
    ids = tokenizer.encode(text, add_special_tokens=True)
    ids = truncate_history(ids, k_init, k_recent)
    return ids


def run_t2_eval(model, probe, observed_df, cf_df, tokenizer, device):
    """Run T2 counterfactual evaluation.

    For each evaluation point in cf_df:
    1. Build cumulative dialogue history from observed data
    2. Encode text → s_t
    3. For each action a: predict s_{t+1}(a)
    4. Decode via probe → predicted Z_{t+1}(a)
    5. Compute predicted and oracle Δz effects
    """
    dev = torch.device(device)
    matched_count = 0
    skipped_count = 0

    predicted_effects_list = []
    oracle_effects_list = []
    boundary_distances_list = []

    model.eval()

    obs_by_episode = {}
    for ep_id, group in observed_df.groupby("episode_id"):
        group = group.sort_values("t")
        obs_by_episode[ep_id] = group

    episode_ids = cf_df["episode_id"].unique()
    logger.info(f"Processing {len(cf_df)} counterfactual eval points across {len(episode_ids)} episodes")

    for ep_idx, ep_id in enumerate(episode_ids):
        if ep_id not in obs_by_episode:
            skipped_count += len(cf_df[cf_df["episode_id"] == ep_id])
            continue

        ep_obs = obs_by_episode[ep_id]
        user_responses = ep_obs["user_response"].tolist()
        agent_utterances = ep_obs["agent_utterance"].tolist()

        ep_cf = cf_df[cf_df["episode_id"] == ep_id]

        for _, cf_row in ep_cf.iterrows():
            t = int(cf_row["t"])

            if t > len(user_responses):
                skipped_count += 1
                continue

            history_text = _build_history_text(agent_utterances, user_responses, t)
            if not history_text.strip():
                skipped_count += 1
                continue

            matched_count += 1

            token_ids = _tokenize_history(history_text, tokenizer)
            max_len = 512
            pad_len = max(0, max_len - len(token_ids))
            padded_ids = token_ids + [tokenizer.pad_token_id] * pad_len
            attn_mask = [1] * len(token_ids) + [0] * pad_len
            padded_ids = padded_ids[:max_len]
            attn_mask = attn_mask[:max_len]

            input_ids = torch.tensor([padded_ids], dtype=torch.long, device=dev)
            attention_mask = torch.tensor([attn_mask], dtype=torch.long, device=dev)

            delta_t = float(cf_row["delta_t"])
            dt_normalized = normalize_time_gap(delta_t)

            z_t_dyn = np.array([cf_row[f"Z_t_{c}"] for c in DYNAMIC_NAMES])

            with torch.no_grad():
                s_t = model.encoder(input_ids, attention_mask, corrupt=False)  # (1, d_s)

            pred_effects = np.zeros((NUM_ACTIONS, NUM_DYNAMIC))
            oracle_effects = np.zeros((NUM_ACTIONS, NUM_DYNAMIC))

            for a_idx, a_name in enumerate(ACTION_NAMES):
                action_tensor = torch.tensor([a_idx], dtype=torch.long, device=dev)
                dt_tensor = torch.tensor([dt_normalized], dtype=torch.float32, device=dev)

                with torch.no_grad():
                    s_next = model.predictor(s_t, action_tensor, dt_tensor)  # (1, d_s)

                pred_z_next = probe.predict(s_next.cpu().numpy())  # (1, NUM_DYNAMIC)

                pred_effects[a_idx] = pred_z_next[0] - z_t_dyn

                # Oracle effect: Δz = E[Z_{t+1}(a)] - Z_t
                oracle_z_next = np.array([
                    cf_row[f"z_next_mean_{a_name}_{c}"]
                    for c in DYNAMIC_NAMES
                ])
                oracle_effects[a_idx] = oracle_z_next - z_t_dyn

            predicted_effects_list.append(pred_effects)
            oracle_effects_list.append(oracle_effects)

            # |backfire-gate logit| (configs/defaults.yaml backfire_gate: w_ga,
            # w_gr, b_bf). evaluate_t2 bins it at 0.5 and 1.5 into near /
            # moderate / far for boundary-stratified sign accuracy.
            arousal = cf_row["Z_t_arousal"]
            resistance = cf_row["Z_t_resistance"]
            gate_logit = 3.0 * arousal + 4.0 * resistance - 3.5
            boundary_distances_list.append(abs(gate_logit))

        if (ep_idx + 1) % 100 == 0:
            logger.info(f"  Processed {ep_idx + 1}/{len(episode_ids)} episodes, "
                        f"{matched_count} matched, {skipped_count} skipped")

    logger.info(f"Total: {matched_count} matched, {skipped_count} skipped")

    if matched_count == 0:
        logger.error("No matching eval points found! Check data alignment.")
        return None

    predicted_effects = np.array(predicted_effects_list)  # (N, A, D)
    oracle_effects_arr = np.array(oracle_effects_list)     # (N, A, D)
    boundary_distances = np.array(boundary_distances_list)  # (N,)

    logger.info(f"Running evaluate_t2: {predicted_effects.shape}")
    result = evaluate_t2(predicted_effects, oracle_effects_arr, boundary_distances)

    return {
        "sign_accuracy": result.sign_accuracy,
        "rank_correlation": result.rank_correlation,
        "boundary_stratified_sign": result.boundary_stratified_sign,
        "n_eval_points": matched_count,
        "n_skipped": skipped_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed of the run to auto-discover; also names the output file")
    parser.add_argument("--config", default="ds64_frozenenc")
    parser.add_argument("--checkpoint", default=None,
                        help="Social-JEPA, Finetuned-Rep or ReconWM checkpoint file "
                             "(overrides auto-discovery)")
    parser.add_argument("--checkpoint-tag", default="best_encoding_r2",
                        help="Auto-discovery looks for social_jepa_<tag>.pt, then <tag>.pt, "
                             "e.g. best_encoding_r2 or best_r2_alpha_100.0")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Ridge alpha (default: sweep over RIDGE_ALPHAS)")
    parser.add_argument("--split", default="id_val",
                        help="Which split to evaluate on (id_val, id_test)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--K", type=int, default=5)
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    data_dir = Path(args.data_dir)
    dev = torch.device(args.device)

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            logger.error(f"Checkpoint not found: {ckpt_path}")
            sys.exit(1)
    else:
        # Auto-discover the latest run of this seed: runs/*seed<N>*/checkpoints/<config>/
        seed_re = re.compile(rf"seed{args.seed}(?!\d)")
        seed_pattern = str(data_dir / "runs" / f"*seed{args.seed}*" / "checkpoints" / args.config)
        ckpt_path = None
        for name in (f"social_jepa_{args.checkpoint_tag}.pt", f"{args.checkpoint_tag}.pt"):
            matches = sorted(
                p for p in glob(str(Path(seed_pattern) / name))
                if seed_re.search(Path(p).parents[2].name)
            )
            if matches:
                ckpt_path = Path(matches[-1])
                break

        if ckpt_path is None:
            logger.error(f"No checkpoint found for seed={args.seed}, config={args.config}, tag={args.checkpoint_tag}")
            logger.error(f"Searched: {seed_pattern}")
            runs_dir = data_dir / "runs"
            if runs_dir.exists():
                logger.error(f"Available runs: {[p.name for p in runs_dir.iterdir() if p.is_dir()]}")
            logger.error("Use --checkpoint to specify exact path")
            sys.exit(1)

    logger.info(f"Using checkpoint: {ckpt_path}")

    model = load_model_from_checkpoint(ckpt_path, str(dev))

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

    observed_df = pd.read_parquet(data_dir / "lid1k_observed.parquet")
    cf_df = pd.read_parquet(data_dir / "lid1k_counterfactual_eval.parquet")

    cf_eval = cf_df[cf_df["split_id"] == args.split].copy()
    logger.info(f"Counterfactual eval points ({args.split}): {len(cf_eval)}")

    if len(cf_eval) == 0:
        logger.error(f"No counterfactual points for split={args.split}")
        logger.error(f"Available splits: {cf_df['split_id'].unique().tolist()}")
        sys.exit(1)

    alphas = [args.alpha] if args.alpha else RIDGE_ALPHAS
    all_results = {}

    for alpha in alphas:
        logger.info(f"\n=== Ridge alpha={alpha} ===")

        probe = train_probe(model, train_loader, str(dev), alpha)

        result = run_t2_eval(
            model, probe, observed_df, cf_eval, tokenizer, str(dev),
        )

        if result is not None:
            all_results[f"alpha_{alpha}"] = result
            logger.info(f"  Sign accuracy: {result['sign_accuracy']:.4f}")
            logger.info(f"  Rank correlation: {result['rank_correlation']:.4f}")
            for region, acc in result['boundary_stratified_sign'].items():
                logger.info(f"  Boundary {region}: {acc:.4f}")

    output = {
        "metadata": {
            "checkpoint": str(ckpt_path),
            "seed": args.seed,
            "config": args.config,
            "split": args.split,
            "alphas": alphas,
        },
        "results": all_results,
    }

    config_suffix = f"_{args.config}" if args.config != "ds64_frozenenc" else ""
    out_path = data_dir / f"t2_results_seed{args.seed}{config_suffix}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"\nSaved T2 results to {out_path}")

    # Timestamped copy, which later runs do not overwrite.
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_dir = data_dir / "runs" / f"{ts}_t2{config_suffix}_seed{args.seed}"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_path = ts_dir / f"t2_results_seed{args.seed}{config_suffix}.json"
    with open(ts_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Timestamped copy: {ts_path}")

    print("\n" + "=" * 60)
    print("  T2 COUNTERFACTUAL EVALUATION SUMMARY")
    print("=" * 60)
    for alpha_key, res in all_results.items():
        print(f"\n  {alpha_key}:")
        print(f"    Sign accuracy:    {res['sign_accuracy']:.4f}")
        print(f"    Rank correlation: {res['rank_correlation']:.4f}")
        for region, acc in res['boundary_stratified_sign'].items():
            print(f"    Boundary {region:>8s}: {acc:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
