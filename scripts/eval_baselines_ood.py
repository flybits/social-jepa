#!/usr/bin/env python3
"""Evaluate the diagnostic baselines on id_test and the five paired OOD splits.

The learned baselines are fit on id_train; MeanReversion needs no fitting.
Reports k=1 R² for all methods and k=1..K multistep R² for
OracleEnc+Dyn and MeanReversion. Results are saved to
<data-dir>/baselines_ood_results.json.

Usage:
    python scripts/eval_baselines_ood.py --data-dir data/lid1k_v1
    python scripts/eval_baselines_ood.py --data-dir data/lid1k_v1 --include-frozen
    python scripts/eval_baselines_ood.py --data-dir data/lid1k_v1 --K 5
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.utils import (
    DYNAMIC_NAMES, NUM_DYNAMIC, NUM_TRAITS, load_config,
)
from social_jepa.baselines import (
    OracleEncoderDynamics,
    MeanReversionPredictor,
    TFIDFProbeBaseline,
    ActionOnlyBaseline,
    FrozenRepDynamics,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("eval_baselines_ood")

# Must match the column lists in run_baselines.py.
DYN_T_COLS = [f"Z_t_{c}" for c in DYNAMIC_NAMES]
DYN_TP1_COLS = [f"Z_tp1_{c}" for c in DYNAMIC_NAMES]
Z_T_COLS = [f"Z_t_{c}" for c in ["openness", "patience", "expertise"] + DYNAMIC_NAMES]
Z_TP1_COLS = [f"Z_tp1_{c}" for c in ["openness", "patience", "expertise"] + DYNAMIC_NAMES]

OOD_SPLITS = [
    "ood_paired_threshold", "ood_paired_delay", "ood_paired_noise",
    "ood_paired_rare", "ood_paired_family",
]


def split_data(df):
    train = df[df["split_id"] == "id_train"]
    val = df[df["split_id"] == "id_val"]
    test = df[df["split_id"] == "id_test"]
    return train, val, test


def build_multistep_windows(df, K=5):
    """Extract K-step windows from episodes for multi-step evaluation.

    Returns list of dicts, each with Z_t, actions[0:K], time_gaps[0:K],
    targets[k] for k=1..K (oracle Z dynamic coords), and domain.
    """
    windows = []
    for ep_id, group in df.groupby("episode_id"):
        group = group.sort_values("t")
        rows = group.to_dict("records")
        T = len(rows)
        for start in range(T - K):
            z_t = np.array([rows[start][c] for c in Z_T_COLS])
            actions = np.array([rows[start + k]["action_id"] for k in range(K)], dtype=np.int32)
            time_gaps = np.array([rows[start + k]["delta_t"] for k in range(K)])
            targets = {}
            for k in range(1, K + 1):
                targets[k] = np.array([rows[start + k][c] for c in DYN_T_COLS])
            windows.append({
                "Z_t": z_t,
                "actions": actions,
                "time_gaps": time_gaps,
                "targets": targets,
                "domain": rows[start]["domain"],
            })
    return windows


def oracle_enc_rollout(oracle_enc, Z_t, actions, time_gaps, K):
    """Autoregressive K-step rollout using the single-step OracleEncoderDynamics."""
    preds = {}
    z_current = Z_t.copy()
    for k in range(K):
        z_dyn = oracle_enc.predict(
            z_current.reshape(1, -1),
            actions[k:k+1],
            time_gaps[k:k+1],
        )[0]
        z_current = z_current.copy()
        z_current[NUM_TRAITS:] = z_dyn
        preds[k + 1] = z_dyn
    return preds


def per_coord_r2(y_true, y_pred):
    r2s = {}
    for j in range(NUM_DYNAMIC):
        r2s[DYNAMIC_NAMES[j]] = float(r2_score(y_true[:, j], y_pred[:, j]))
    r2s["mean"] = float(np.mean(list(r2s.values())))
    return r2s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--include-frozen", action="store_true",
                        help="Include FrozenRep+Dyn (requires SimCSE)")
    parser.add_argument("--K", type=int, default=5,
                        help="Max rollout horizon for OracleEnc+Dyn/MeanReversion multistep (default 5)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    df = pd.read_parquet(data_dir / "lid1k_observed.parquet")
    cfg = load_config()
    train, val, test = split_data(df)
    logger.info(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

    logger.info("Training OracleEnc+Dyn...")
    oracle = OracleEncoderDynamics(hidden=(512, 512), max_iter=500)
    oracle.fit(train[Z_T_COLS].values, train[Z_TP1_COLS].values,
               train["action_id"].values, train["delta_t"].values)

    mr = MeanReversionPredictor(cfg)

    logger.info("Training TF-IDF+Ridge...")
    tfidf = TFIDFProbeBaseline(max_features=10000)
    tfidf.fit(train["user_response"].tolist(), train[Z_TP1_COLS].values)

    logger.info("Training ActionOnly...")
    act = ActionOnlyBaseline(hidden=(64, 32), window=5, max_iter=500)
    act.fit(train["action_id"].values, train["delta_t"].values, train[Z_TP1_COLS].values)

    frozen = None
    frozen_probe = None
    if args.include_frozen:
        logger.info("Training FrozenRep+Dyn (SimCSE)...")
        frozen = FrozenRepDynamics(hidden=(512, 512), max_iter=500)
        train_emb = frozen.encode(train["user_response"].tolist())
        train_ep_ids = train["episode_id"].values
        train_intra = np.array([
            train_ep_ids[i] == train_ep_ids[i + 1] for i in range(len(train_ep_ids) - 1)
        ])
        frozen.fit_dynamics(
            train_emb[:-1][train_intra], train["action_id"].values[:-1][train_intra],
            train["delta_t"].values[:-1][train_intra], train_emb[1:][train_intra],
        )
        from sklearn.linear_model import RidgeCV
        frozen_probe = RidgeCV(alphas=[1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0], cv=5)
        frozen_probe.fit(train_emb, train[DYN_T_COLS].values)
        logger.info(f"  FrozenRep+Dyn probe alpha={frozen_probe.alpha_}")

    def eval_split(split_name, split_df):
        res = {}
        targets = split_df[DYN_TP1_COLS].values

        pred = oracle.predict(split_df[Z_T_COLS].values,
                              split_df["action_id"].values, split_df["delta_t"].values)
        res["OracleEnc+Dyn"] = per_coord_r2(targets, pred)

        mr_preds = np.zeros((len(split_df), NUM_DYNAMIC))
        for domain_name in split_df["domain"].unique():
            mask = split_df["domain"] == domain_name
            Z_t = split_df.loc[mask, Z_T_COLS].values
            mr_preds[mask.values] = mr.predict(Z_t, domain_name, k=1)
        res["MeanReversion"] = per_coord_r2(targets, mr_preds)

        tfidf_pred = tfidf.predict(split_df["user_response"].tolist())
        res["TF-IDF+Ridge"] = per_coord_r2(targets, tfidf_pred)

        act_pred = act.predict(split_df["action_id"].values, split_df["delta_t"].values)
        res["ActionOnly"] = per_coord_r2(targets, act_pred)

        if frozen is not None and frozen_probe is not None:
            emb = frozen.encode(split_df["user_response"].tolist())
            ep_ids = split_df["episode_id"].values
            intra = np.array([ep_ids[i] == ep_ids[i + 1] for i in range(len(ep_ids) - 1)])
            pred_emb = frozen.predict_dynamics(
                emb[:-1][intra], split_df["action_id"].values[:-1][intra],
                split_df["delta_t"].values[:-1][intra],
            )
            decoded = frozen_probe.predict(pred_emb)
            ood_targets = split_df[DYN_T_COLS].values[1:][intra]
            res["FrozenRep+Dyn"] = per_coord_r2(ood_targets, decoded)

        return res

    results = {}

    logger.info("\n=== id_test ===")
    results["id_test"] = eval_split("id_test", test)
    for m, r in results["id_test"].items():
        logger.info(f"  {m}: k=1 mean R²={r['mean']:+.4f}")

    for ood_split in OOD_SPLITS:
        ood_df = df[df["split_id"] == ood_split]
        if len(ood_df) == 0:
            logger.warning(f"  No data for {ood_split}")
            continue
        logger.info(f"\n=== {ood_split} ({len(ood_df)} rows) ===")
        results[ood_split] = eval_split(ood_split, ood_df)
        for m, r in results[ood_split].items():
            logger.info(f"  {m}: k=1 mean R²={r['mean']:+.4f}")

    K = args.K
    multistep_results = {}

    all_splits = [("id_test", test)] + [
        (s, df[df["split_id"] == s]) for s in OOD_SPLITS
    ]

    for split_name, split_df in all_splits:
        if len(split_df) == 0:
            continue
        logger.info(f"\n=== Multistep k=1..{K}: {split_name} ===")
        windows = build_multistep_windows(split_df, K=K)
        logger.info(f"  {len(windows)} evaluation windows")
        if len(windows) < 10:
            logger.warning(f"  Too few windows for {split_name}, skipping multistep")
            continue

        split_ms = {}
        for k_eval in range(1, K + 1):
            targets_k = np.array([w["targets"][k_eval] for w in windows])

            oracle_preds = np.zeros((len(windows), NUM_DYNAMIC))
            for i, w in enumerate(windows):
                rollout = oracle_enc_rollout(oracle, w["Z_t"], w["actions"], w["time_gaps"], k_eval)
                oracle_preds[i] = rollout[k_eval]
            split_ms[f"OracleEnc+Dyn (k={k_eval})"] = per_coord_r2(targets_k, oracle_preds)

            mr_preds_k = np.zeros((len(windows), NUM_DYNAMIC))
            for i, w in enumerate(windows):
                mr_preds_k[i] = mr.predict(w["Z_t"], w["domain"], k=k_eval)
            split_ms[f"MeanReversion (k={k_eval})"] = per_coord_r2(targets_k, mr_preds_k)

            logger.info(f"  k={k_eval}: OracleEnc+Dyn={split_ms[f'OracleEnc+Dyn (k={k_eval})']['mean']:+.4f}  "
                        f"MeanReversion={split_ms[f'MeanReversion (k={k_eval})']['mean']:+.4f}")

        multistep_results[split_name] = split_ms

    out_path = data_dir / "baselines_ood_results.json"
    # Each split's dict holds the k=1 entries (keyed by method) and the multistep
    # entries (keyed "<method> (k=<k>)").
    for split_name in multistep_results:
        if split_name not in results:
            results[split_name] = {}
        results[split_name].update(multistep_results[split_name])

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    logger.info(f"\nResults saved to {out_path}")
    logger.info(f"Includes k=1 for all methods + k=1..{K} multistep for OracleEnc+Dyn/MeanReversion")


if __name__ == "__main__":
    main()
