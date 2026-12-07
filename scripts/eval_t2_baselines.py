#!/usr/bin/env python
"""Evaluate T2 counterfactual action-effect prediction for non-JEPA baselines.

Fits OracleEnc+Dyn and ActionOnly on id_train; MeanReversion uses the
domain equilibria and reversion rates from configs/defaults.yaml. Each
baseline's predicted effects are scored against the oracle Monte Carlo
effects in lid1k_counterfactual_eval.parquet.

Usage:
    python scripts/eval_t2_baselines.py --data-dir data/lid1k_v1
    python scripts/eval_t2_baselines.py --data-dir data/lid1k_v1 --split id_test
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.baselines import (
    ActionOnlyBaseline,
    MeanReversionPredictor,
    OracleEncoderDynamics,
)
from social_jepa.evaluation import evaluate_t2
from social_jepa.utils import (
    ACTION_NAMES,
    DYNAMIC_NAMES,
    NUM_ACTIONS,
    NUM_DYNAMIC,
    NUM_TRAITS,
    load_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_t2_baselines")

# Must match the column lists in run_baselines.py (traits, then dynamic coordinates).
Z_T_COLS = [f"Z_t_{c}" for c in ["openness", "patience", "expertise"] + DYNAMIC_NAMES]
Z_TP1_COLS = [f"Z_tp1_{c}" for c in ["openness", "patience", "expertise"] + DYNAMIC_NAMES]


def compute_boundary_distance(cf_row: pd.Series) -> float:
    """Absolute backfire-gate logit at Z_t, as in eval_t2.py.

    The weights and bias are the backfire_gate values in configs/defaults.yaml,
    hardcoded here.
    """
    arousal = cf_row["Z_t_arousal"]
    resistance = cf_row["Z_t_resistance"]
    gate_logit = 3.0 * arousal + 4.0 * resistance - 3.5
    return abs(gate_logit)


def extract_oracle_effects(cf_row: pd.Series) -> np.ndarray:
    """Extract (NUM_ACTIONS, NUM_DYNAMIC) oracle effects from a cf row.

    Oracle effect for action a, coordinate c:
        z_next_mean_{ACTION_NAME}_{COORD} - Z_t_{COORD}
    """
    effects = np.zeros((NUM_ACTIONS, NUM_DYNAMIC))
    for a_idx, a_name in enumerate(ACTION_NAMES):
        for c_idx, c_name in enumerate(DYNAMIC_NAMES):
            z_next = cf_row[f"z_next_mean_{a_name}_{c_name}"]
            z_t = cf_row[f"Z_t_{c_name}"]
            effects[a_idx, c_idx] = z_next - z_t
    return effects


def t2_oracle_enc_dyn(
    oracle_enc: OracleEncoderDynamics,
    cf_df: pd.DataFrame,
) -> np.ndarray:
    """Predict T2 effects using OracleEncoderDynamics.

    For each eval point, batch-predict all 8 actions with the same Z_t.
    """
    N = len(cf_df)
    predicted_effects = np.zeros((N, NUM_ACTIONS, NUM_DYNAMIC))

    for i, (_, row) in enumerate(cf_df.iterrows()):
        z_t_full = np.array([row[c] for c in Z_T_COLS])  # (9,)
        z_t_dyn = z_t_full[NUM_TRAITS:]  # (6,)
        delta_t = float(row["delta_t"])

        Z_t_rep = np.tile(z_t_full[None, :], (NUM_ACTIONS, 1))  # (8, 9)
        actions_8 = np.arange(NUM_ACTIONS)
        dt_rep = np.full(NUM_ACTIONS, delta_t)

        pred_dyn = oracle_enc.predict(Z_t_rep, actions_8, dt_rep)  # (8, 6)
        predicted_effects[i] = pred_dyn - z_t_dyn[None, :]

    return predicted_effects


def t2_mean_reversion(
    mr: MeanReversionPredictor,
    cf_df: pd.DataFrame,
) -> np.ndarray:
    """Predict T2 effects using MeanReversion.

    Action-independent: all 8 effects are identical per eval point.
    Spearman is undefined for these constant scores, so evaluate_t2 skips
    every point and reports rank correlation 0.0.
    """
    N = len(cf_df)
    predicted_effects = np.zeros((N, NUM_ACTIONS, NUM_DYNAMIC))

    for i, (_, row) in enumerate(cf_df.iterrows()):
        z_t_full = np.array([row[c] for c in Z_T_COLS])
        z_t_dyn = z_t_full[NUM_TRAITS:]
        domain = row["domain"]

        mr_pred = mr.predict(z_t_full, domain, k=1)  # (6,)
        effect = mr_pred - z_t_dyn  # (6,)
        predicted_effects[i] = np.tile(effect[None, :], (NUM_ACTIONS, 1))

    return predicted_effects


def t2_action_only(
    act: ActionOnlyBaseline,
    cf_df: pd.DataFrame,
    observed_df: pd.DataFrame,
) -> np.ndarray:
    """Predict T2 effects using ActionOnly baseline.

    For each eval point and each proposed action a:
    1. Get observed action/time_gap history for the episode up to turn t
    2. Append (a, delta_t) at position t
    3. Build features from augmented array and predict
    """
    N = len(cf_df)
    predicted_effects = np.zeros((N, NUM_ACTIONS, NUM_DYNAMIC))

    obs_by_episode = {}
    for ep_id, group in observed_df.groupby("episode_id"):
        group = group.sort_values("t")
        obs_by_episode[ep_id] = group

    skipped = 0
    for i, (_, row) in enumerate(cf_df.iterrows()):
        ep_id = row["episode_id"]
        t = int(row["t"])
        delta_t = float(row["delta_t"])

        if ep_id not in obs_by_episode:
            skipped += 1
            continue

        ep_obs = obs_by_episode[ep_id]
        ep_actions = ep_obs["action_id"].values
        ep_tgaps = ep_obs["delta_t"].values

        z_t_full = np.array([row[c] for c in Z_T_COLS])
        z_t_dyn = z_t_full[NUM_TRAITS:]

        for a in range(NUM_ACTIONS):
            aug_actions = np.append(ep_actions[:t], a)
            aug_tgaps = np.append(ep_tgaps[:t], delta_t)

            feats = act._build_features(aug_actions, aug_tgaps)
            pred_dyn = act.model.predict(feats[-1:])  # last row = position t
            predicted_effects[i, a] = pred_dyn[0] - z_t_dyn

    if skipped > 0:
        logger.warning(f"ActionOnly: skipped {skipped}/{N} points (missing episodes)")

    return predicted_effects


def main():
    parser = argparse.ArgumentParser(
        description="T2 counterfactual eval for non-JEPA baselines"
    )
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--split", default="id_val",
                        choices=["id_val", "id_test"],
                        help="Counterfactual eval split")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    logger.info(f"Loading data from {data_dir}...")
    observed_df = pd.read_parquet(data_dir / "lid1k_observed.parquet")
    cf_df = pd.read_parquet(data_dir / "lid1k_counterfactual_eval.parquet")

    train = observed_df[observed_df["split_id"] == "id_train"]
    cf_eval = cf_df[cf_df["split_id"] == args.split].copy()

    logger.info(f"Train rows: {len(train)}")
    logger.info(f"Counterfactual eval points ({args.split}): {len(cf_eval)}")

    if len(cf_eval) == 0:
        logger.error(f"No counterfactual points for split={args.split}")
        sys.exit(1)

    logger.info("Extracting oracle effects and boundary distances...")
    oracle_effects = np.zeros((len(cf_eval), NUM_ACTIONS, NUM_DYNAMIC))
    boundary_distances = np.zeros(len(cf_eval))

    for i, (_, row) in enumerate(cf_eval.iterrows()):
        oracle_effects[i] = extract_oracle_effects(row)
        boundary_distances[i] = compute_boundary_distance(row)

    logger.info(f"Oracle effects shape: {oracle_effects.shape}")
    logger.info(f"Boundary distances: mean={boundary_distances.mean():.3f}, "
                f"near(<0.5)={np.sum(boundary_distances < 0.5)}, "
                f"moderate={np.sum((boundary_distances >= 0.5) & (boundary_distances < 1.5))}, "
                f"far(>=1.5)={np.sum(boundary_distances >= 1.5)}")

    cfg = load_config()
    all_results = {}

    logger.info("\n=== Training OracleEnc+Dyn ===")
    oracle_enc = OracleEncoderDynamics(hidden=(512, 512), max_iter=500)
    oracle_enc.fit(
        train[Z_T_COLS].values, train[Z_TP1_COLS].values,
        train["action_id"].values, train["delta_t"].values,
    )
    logger.info("Predicting T2 effects (OracleEnc+Dyn)...")
    pred_oracle = t2_oracle_enc_dyn(oracle_enc, cf_eval)
    result_oracle = evaluate_t2(pred_oracle, oracle_effects, boundary_distances)
    all_results["OracleEnc+Dyn"] = {
        "sign_accuracy": result_oracle.sign_accuracy,
        "rank_correlation": result_oracle.rank_correlation,
        "boundary_stratified_sign": result_oracle.boundary_stratified_sign,
    }
    logger.info(f"  Sign accuracy:    {result_oracle.sign_accuracy:.4f}")
    logger.info(f"  Rank correlation: {result_oracle.rank_correlation:.4f}")

    logger.info("\n=== MeanReversion T2 ===")
    mr = MeanReversionPredictor(cfg)
    pred_mr = t2_mean_reversion(mr, cf_eval)
    result_mr = evaluate_t2(pred_mr, oracle_effects, boundary_distances)
    all_results["MeanReversion"] = {
        "sign_accuracy": result_mr.sign_accuracy,
        "rank_correlation": result_mr.rank_correlation,
        "boundary_stratified_sign": result_mr.boundary_stratified_sign,
    }
    logger.info(f"  Sign accuracy:    {result_mr.sign_accuracy:.4f}")
    logger.info(f"  Rank correlation: {result_mr.rank_correlation:.4f}")
    logger.info("  (Rank corr expected ~0/NaN: all actions produce identical effects)")

    logger.info("\n=== Training ActionOnly baseline ===")
    act = ActionOnlyBaseline(hidden=(64, 32), window=5, max_iter=500)
    act.fit(
        train["action_id"].values, train["delta_t"].values,
        train[Z_TP1_COLS].values,
    )
    logger.info("Predicting T2 effects (ActionOnly)...")
    pred_act = t2_action_only(act, cf_eval, observed_df)
    result_act = evaluate_t2(pred_act, oracle_effects, boundary_distances)
    all_results["ActionOnly"] = {
        "sign_accuracy": result_act.sign_accuracy,
        "rank_correlation": result_act.rank_correlation,
        "boundary_stratified_sign": result_act.boundary_stratified_sign,
    }
    logger.info(f"  Sign accuracy:    {result_act.sign_accuracy:.4f}")
    logger.info(f"  Rank correlation: {result_act.rank_correlation:.4f}")

    output = {
        "metadata": {
            "split": args.split,
            "n_eval_points": len(cf_eval),
            "data_dir": str(data_dir),
        },
        "results": all_results,
    }

    out_path = data_dir / f"t2_baseline_results_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"\nSaved results to {out_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_dir = data_dir / "runs" / f"{ts}_t2_baselines"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_path = ts_dir / f"t2_baseline_results_{args.split}.json"
    with open(ts_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Timestamped copy: {ts_path}")

    print("\n" + "=" * 78)
    print("  T2 COUNTERFACTUAL BASELINE RESULTS")
    print("=" * 78)
    header = f"  {'Baseline':<22s} | {'Sign Acc':>9s} | {'Rank Corr':>9s}"
    header += f" | {'Near':>7s} | {'Mod':>7s} | {'Far':>7s}"
    print(header)
    print("  " + "-" * 74)

    for name in ["OracleEnc+Dyn", "ActionOnly", "MeanReversion"]:
        r = all_results[name]
        strat = r["boundary_stratified_sign"]
        near = f"{strat.get('near', float('nan')):.4f}" if "near" in strat else "   N/A"
        mod = f"{strat.get('moderate', float('nan')):.4f}" if "moderate" in strat else "   N/A"
        far = f"{strat.get('far', float('nan')):.4f}" if "far" in strat else "   N/A"

        rc = r["rank_correlation"]
        rc_str = f"{rc:.4f}" if rc != 0.0 else "  ~0/NaN"

        print(f"  {name:<22s} | {r['sign_accuracy']:9.4f} | {rc_str:>9s}"
              f" | {near:>7s} | {mod:>7s} | {far:>7s}")

    print("=" * 78)
    print()


if __name__ == "__main__":
    main()
