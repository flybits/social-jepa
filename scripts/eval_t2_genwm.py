#!/usr/bin/env python
r"""Evaluate T2 counterfactual action-effect prediction for GenWM baselines.

For each evaluation state in the counterfactual set:
1. Build input prefix with each of 8 counterfactual actions
2. Generate text via fine-tuned GenWM (GPT-2, OPT-125M or OPT-350M)
3. Encode generated text via frozen SimCSE-RoBERTa-Large
4. Decode predicted Z_{t+1}(a) with a Ridge probe and compare against oracle
   MC effects. The probe maps SimCSE embeddings of GenWM's generations for
   the ID-train inputs to oracle Z_{t+1}.

Reports the same metrics as eval_t2.py: sign accuracy, rank correlation and
boundary-stratified sign accuracy.

Usage:
    python scripts/eval_t2_genwm.py \
        --data-dir data/lid1k_v1 \
        --genwm-checkpoint path/to/genwm_ckpt_gpt2_seed42 \
        --seed 42

    # OPT-125M variant:
    python scripts/eval_t2_genwm.py \
        --data-dir data/lid1k_v1 \
        --genwm-checkpoint path/to/genwm_ckpt_opt-125m_seed42 \
        --genwm-model facebook/opt-125m \
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.baselines import FrozenRepDynamics, GenWMBaseline
from social_jepa.evaluation import evaluate_t2
from social_jepa.utils import (
    ACTION_NAMES,
    DYNAMIC_NAMES,
    NUM_ACTIONS,
    NUM_DYNAMIC,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_t2_genwm")

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def truncate_texts(texts: List[str], max_words: int) -> Tuple[List[str], int]:
    """Truncate generated texts to max_words. Returns (texts, n_truncated)."""
    truncated = []
    n = 0
    for t in texts:
        words = t.split()
        if len(words) > max_words:
            truncated.append(" ".join(words[:max_words]))
            n += 1
        else:
            truncated.append(t)
    return truncated, n


def compute_genwm_p95(real_texts: List[str]) -> int:
    """Compute p95 word count from real target texts."""
    word_counts = [len(t.split()) for t in real_texts]
    return int(np.percentile(word_counts, 95))


def main():
    parser = argparse.ArgumentParser(description="GenWM T2 counterfactual evaluation")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--genwm-checkpoint", type=str, required=True,
                        help="Path to saved GenWM checkpoint directory (contains model.pt)")
    parser.add_argument("--genwm-model", type=str, default="openai-community/gpt2",
                        help="HuggingFace model name (must match checkpoint)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=str, default="id_test")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Generation batch size")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Ridge alpha (default: sweep RIDGE_ALPHAS)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    logger.info("Loading data...")
    observed_df = pd.read_parquet(data_dir / "lid1k_observed.parquet")
    cf_df = pd.read_parquet(data_dir / "lid1k_counterfactual_eval.parquet")
    split_manifest = json.loads((data_dir / "split_manifest.json").read_text())

    split_eps = set(split_manifest["splits"][args.split])
    cf_eval = cf_df[cf_df["episode_id"].isin(split_eps)].copy()
    logger.info(f"Counterfactual eval points ({args.split}): {len(cf_eval)}")

    train_eps = set(split_manifest["splits"]["id_train"])
    train_df = observed_df[observed_df["episode_id"].isin(train_eps)].copy()
    eval_obs = observed_df[observed_df["episode_id"].isin(split_eps)].copy()

    logger.info(f"Loading GenWM from {args.genwm_checkpoint}...")
    genwm = GenWMBaseline(
        model_name=args.genwm_model,
        batch_size=args.batch_size,
    )
    genwm.load_checkpoint(args.genwm_checkpoint)

    train_inputs, train_targets = genwm.prepare_pairs_from_df(train_df)
    p95_words = compute_genwm_p95(train_targets)
    logger.info(f"p95 word count (train targets): {p95_words}")

    logger.info("Generating on train set for probe training...")
    train_generated = genwm.generate(train_inputs, seed=args.seed, batch_size=args.batch_size)
    train_generated, n_trunc = truncate_texts(train_generated, max_words=p95_words)
    logger.info(f"  Truncated {n_trunc}/{len(train_generated)} train generations to {p95_words} words")

    logger.info("Encoding train generations via SimCSE...")
    simcse_encoder = FrozenRepDynamics()
    train_gen_emb = simcse_encoder.encode(train_generated)

    train_Z = np.array([
        [row[f"Z_tp1_{c}"] for c in DYNAMIC_NAMES]
        for _, row in train_df.sort_values(["episode_id", "t"]).iterrows()
    ])
    # train_inputs and train_Z are both in (episode_id, t) order; the assert
    # checks only that the lengths match.
    assert len(train_gen_emb) == len(train_Z), (
        f"Mismatch: {len(train_gen_emb)} embeddings vs {len(train_Z)} oracle Z rows"
    )

    probes = {}
    if args.alpha is not None:
        alphas_to_try = [args.alpha]
    else:
        alphas_to_try = RIDGE_ALPHAS

    for alpha in alphas_to_try:
        probe = Ridge(alpha=alpha)
        probe.fit(train_gen_emb, train_Z)
        probes[alpha] = probe
    logger.info(f"Trained Ridge probes at {len(probes)} alpha values")

    logger.info(f"\n=== GenWM T2 Counterfactual Evaluation ({args.split}) ===")

    obs_by_episode = {}
    for ep_id, group in eval_obs.groupby("episode_id"):
        obs_by_episode[ep_id] = group.sort_values("t")

    # Generate and encode once per eval point; probe decoding runs per alpha below.
    predicted_effects_all = []  # list of (gen_embeddings (8, 1024), z_t_dyn) pairs
    oracle_effects_all = []
    boundary_distances_all = []
    n_matched = 0
    n_skipped = 0

    episode_ids = cf_eval["episode_id"].unique()
    logger.info(f"Processing {len(cf_eval)} eval points across {len(episode_ids)} episodes")

    for ep_idx, ep_id in enumerate(episode_ids):
        if ep_id not in obs_by_episode:
            n_skipped += len(cf_eval[cf_eval["episode_id"] == ep_id])
            continue

        ep_obs = obs_by_episode[ep_id]
        user_responses = ep_obs["user_response"].tolist()
        agent_utterances = ep_obs["agent_utterance"].tolist()

        ep_cf = cf_eval[cf_eval["episode_id"] == ep_id]

        for _, cf_row in ep_cf.iterrows():
            t = int(cf_row["t"])
            if t > len(user_responses):
                n_skipped += 1
                continue

            delta_t = float(cf_row["delta_t"])
            z_t_dyn = np.array([cf_row[f"Z_t_{c}"] for c in DYNAMIC_NAMES])

            action_inputs = []
            for a_name in ACTION_NAMES:
                inp = GenWMBaseline.format_input(
                    agent_utterances, user_responses,
                    action_name=a_name, delta_t=delta_t,
                    up_to_t=t,
                )
                action_inputs.append(inp)

            generated_texts = genwm.generate(
                action_inputs, seed=args.seed, batch_size=min(8, args.batch_size),
            )
            generated_texts, _ = truncate_texts(generated_texts, max_words=p95_words)

            gen_embeddings = simcse_encoder.encode(generated_texts)  # (8, 1024)

            oracle_effects = np.zeros((NUM_ACTIONS, NUM_DYNAMIC))

            for a_idx, a_name in enumerate(ACTION_NAMES):
                oracle_z_next = np.array([
                    cf_row[f"z_next_mean_{a_name}_{c}"] for c in DYNAMIC_NAMES
                ])
                oracle_effects[a_idx] = oracle_z_next - z_t_dyn

            predicted_effects_all.append((gen_embeddings, z_t_dyn))
            oracle_effects_all.append(oracle_effects)

            # Backfire-gate boundary distance, as in eval_t2.py.
            arousal = cf_row["Z_t_arousal"]
            resistance = cf_row["Z_t_resistance"]
            gate_logit = 3.0 * arousal + 4.0 * resistance - 3.5
            boundary_distances_all.append(abs(gate_logit))

            n_matched += 1

        if (ep_idx + 1) % 50 == 0:
            logger.info(
                f"  {ep_idx + 1}/{len(episode_ids)} episodes, "
                f"{n_matched} matched, {n_skipped} skipped"
            )

    logger.info(f"Total: {n_matched} matched, {n_skipped} skipped")

    if n_matched == 0:
        logger.error("No matching eval points!")
        return

    results_by_alpha = {}

    for alpha, probe in probes.items():
        pred_effects_decoded = []
        for gen_embs, z_t_dyn in predicted_effects_all:
            pred_z_next = probe.predict(gen_embs)  # (8, NUM_DYNAMIC)
            pred_effects = pred_z_next - z_t_dyn[None, :]  # (8, NUM_DYNAMIC)
            pred_effects_decoded.append(pred_effects)

        pred_arr = np.array(pred_effects_decoded)
        oracle_arr = np.array(oracle_effects_all)
        bd_arr = np.array(boundary_distances_all)

        t2_result = evaluate_t2(pred_arr, oracle_arr, bd_arr)
        t2_dict = {
            "sign_accuracy": t2_result.sign_accuracy,
            "rank_correlation": t2_result.rank_correlation,
            "boundary_stratified_sign": t2_result.boundary_stratified_sign,
        }
        results_by_alpha[alpha] = t2_dict

        logger.info(
            f"  alpha={alpha}: sign_acc={t2_dict['sign_accuracy']:.4f}, "
            f"rank_corr={t2_dict['rank_correlation']:.4f}"
        )

    model_short = args.genwm_model.split("/")[-1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = data_dir / "runs" / f"{timestamp}_genwm_t2_{model_short}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "task": "T2_counterfactual",
        "method": f"GenWM({model_short})",
        "split": args.split,
        "seed": args.seed,
        "genwm_checkpoint": str(args.genwm_checkpoint),
        "genwm_model": args.genwm_model,
        "n_eval_points": n_matched,
        "n_skipped": n_skipped,
        "p95_words": p95_words,
        "results_by_alpha": results_by_alpha,
    }

    out_path = run_dir / "genwm_t2_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    logger.info(f"Saved to {out_path}")

    conv_path = data_dir / f"genwm_t2_{model_short}_seed{args.seed}_{args.split}.json"
    with open(conv_path, "w") as f:
        json.dump(output, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    logger.info(f"Convenience copy: {conv_path}")


if __name__ == "__main__":
    main()
