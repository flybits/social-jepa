#!/usr/bin/env python
r"""Run the diagnostic baselines on LID-Bench.

Prints a results table and writes the results to baseline_results.json in
the run folder.

Evaluates OracleEnc+Dyn, MeanReversion, TF-IDF+Ridge and ActionOnly.
Optional: GenWM (--include-genwm) with its hidden-state probe
(--genwm-internal-probe).

Usage:
    python scripts/run_baselines.py --data-dir data/lid1k_v1

    # GenWM training and evaluation, as in the paper (one seed):
    python scripts/run_baselines.py --data-dir data/lid1k_v1 --include-genwm \
        --genwm-model openai-community/gpt2 --genwm-epochs 3 --genwm-internal-probe \
        --eval-split id_test --seed 42
"""

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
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
    GenWMBaseline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_baselines")

DYN_T_COLS = [f"Z_t_{c}" for c in DYNAMIC_NAMES]
DYN_TP1_COLS = [f"Z_tp1_{c}" for c in DYNAMIC_NAMES]
Z_T_COLS = [f"Z_t_{c}" for c in ["openness", "patience", "expertise"] + DYNAMIC_NAMES]
Z_TP1_COLS = [f"Z_tp1_{c}" for c in ["openness", "patience", "expertise"] + DYNAMIC_NAMES]
RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def split_data(df):
    train = df[df["split_id"] == "id_train"]
    val = df[df["split_id"] == "id_val"]
    test = df[df["split_id"] == "id_test"]
    return train, val, test


def per_coord_r2(y_true, y_pred):
    r2s = {}
    for j in range(NUM_DYNAMIC):
        r2s[DYNAMIC_NAMES[j]] = float(r2_score(y_true[:, j], y_pred[:, j]))
    r2s["mean"] = float(np.mean(list(r2s.values())))
    return r2s


def build_multistep_windows(df, K=5):
    """Extract K-step windows from episodes for multi-step evaluation.

    Returns list of dicts, each with Z_t, actions[0:K], time_gaps[0:K],
    targets[k] (the six dynamic coordinates of Z_{t+k}) for k=1..K, and domain.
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


def print_results_table(results, title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    header = f"{'Baseline':<35s}"
    for c in DYNAMIC_NAMES:
        header += f" {c:>10s}"
    header += f" {'MEAN':>10s}"
    print(header)
    print("-" * 80)

    for name, r2s in sorted(results.items(), key=lambda x: -x[1]["mean"]):
        row = f"{name:<35s}"
        for c in DYNAMIC_NAMES:
            row += f" {r2s[c]:10.4f}"
        row += f" {r2s['mean']:10.4f}"
        print(row)

    print("=" * 80)


def genwm_diagnostics(real_texts, gen_texts, logger):
    """Log length statistics and sample generated/real pairs for GenWM.

    Returns (p95_real_words, metrics_dict).
    """
    import random
    random.seed(42)

    real_lens = [len(t.split()) for t in real_texts]
    gen_lens = [len(t.split()) for t in gen_texts]
    n_empty = sum(1 for t in gen_texts if len(t.strip()) == 0)

    metrics = {
        "real_words_mean": round(float(np.mean(real_lens)), 1),
        "real_words_median": int(np.median(real_lens)),
        "real_words_p95": int(np.percentile(real_lens, 95)),
        "gen_words_mean": round(float(np.mean(gen_lens)), 1),
        "gen_words_median": int(np.median(gen_lens)),
        "gen_words_p95": int(np.percentile(gen_lens, 95)),
        "empty_generations": n_empty,
        "total_generations": len(gen_texts),
    }

    logger.info("  === GenWM Diagnostic Report ===")
    logger.info(
        f"  Real  (words): mean={np.mean(real_lens):.1f}, "
        f"median={np.median(real_lens):.0f}, "
        f"p5={np.percentile(real_lens, 5):.0f}, "
        f"p95={np.percentile(real_lens, 95):.0f}"
    )
    logger.info(
        f"  Gen'd (words): mean={np.mean(gen_lens):.1f}, "
        f"median={np.median(gen_lens):.0f}, "
        f"p5={np.percentile(gen_lens, 5):.0f}, "
        f"p95={np.percentile(gen_lens, 95):.0f}"
    )

    if n_empty:
        logger.warning(f"  Empty generations: {n_empty}/{len(gen_texts)}")

    logger.info("  --- Sample comparisons (5 random) ---")
    indices = random.sample(range(len(real_texts)), min(5, len(real_texts)))
    for idx in indices:
        logger.info(f"  [REAL {idx:>4d}] {real_texts[idx][:300]}")
        logger.info(f"  [GEN  {idx:>4d}] {gen_texts[idx][:300]}")
        logger.info("")

    return int(np.percentile(real_lens, 95)), metrics


def truncate_texts(texts, max_words):
    """Truncate each text to at most max_words words."""
    out, n_trunc = [], 0
    for t in texts:
        words = t.split()
        if len(words) > max_words:
            out.append(" ".join(words[:max_words]))
            n_trunc += 1
        else:
            out.append(t)
    return out, n_trunc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--include-genwm", action="store_true",
                        help="Train and evaluate the GenWM baseline (model set by --genwm-model)")
    parser.add_argument("--genwm-internal-probe", action="store_true",
                        help="Also fit Ridge probes on GenWM's last-layer hidden states")
    parser.add_argument("--genwm-internal-only", action="store_true",
                        help="Run only the hidden-state probes; skip text generation and SimCSE "
                             "(requires --genwm-checkpoint; implies --include-genwm and "
                             "--genwm-internal-probe)")
    parser.add_argument("--genwm-epochs", type=int, default=3)
    parser.add_argument("--genwm-lr", type=float, default=None,
                        help="Learning rate for GenWM fine-tuning (default: 2e-5 for OPT models, 5e-5 otherwise)")
    parser.add_argument("--genwm-model", type=str, default="openai-community/gpt2",
                        help="HuggingFace model for GenWM (e.g. facebook/opt-125m)")
    parser.add_argument("--genwm-max-length", type=int, choices=[512, 768], default=768,
                        help="GenWM training sequence limit in tokens. The paper used 512 "
                             "(see KNOWN_ISSUES.md)")
    parser.add_argument("--skip-genwm-ood", action="store_true",
                        help="Skip GenWM OOD evaluation (text-decoded and hidden-state probes)")
    parser.add_argument("--genwm-checkpoint", type=str, default=None,
                        help="Path to saved GenWM checkpoint directory. "
                             "If provided, skip training and load from checkpoint.")
    parser.add_argument("--data-fractions", type=str, default=None,
                        help="Comma-separated fractions for data-efficiency ablation (e.g. 0.25,0.5,1.0)")
    parser.add_argument("--K", type=int, default=5, help="Multi-step horizon")
    parser.add_argument("--seed", type=int, default=42,
                        help="Global random seed for reproducibility")
    parser.add_argument("--eval-split", default="id_val",
                        choices=["id_val", "id_test"],
                        help="Split to evaluate on. Models and probes are fit on id_train "
                             "and GenWM keeps its best epoch by id_val loss; this controls "
                             "only where final metrics are computed.")
    args = parser.parse_args()

    if args.genwm_internal_only:
        args.genwm_internal_probe = True
        args.include_genwm = True

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    df = pd.read_parquet(data_dir / "lid1k_observed.parquet")
    cfg = load_config()
    K = args.K

    train, val, test = split_data(df)
    eval_df = val if args.eval_split == "id_val" else test
    logger.info(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}, "
                f"Eval split: {args.eval_split} ({len(eval_df)} rows)")

    results_k1 = {}
    results_multistep = {}
    diagnostics = {}  # Collected throughout, saved to JSON + summary file
    genwm_detailed = {}  # Populated if --include-genwm; matches eval_multistep.py format
    genwm_internal = {}  # Populated if --genwm-internal-probe; hidden-state probe results

    # OracleEnc+Dyn: the true Z_t as the encoding, with learned dynamics
    logger.info("Training OracleEnc+Dyn...")
    oracle_enc = OracleEncoderDynamics(hidden=(512, 512), max_iter=500)
    oracle_enc.fit(
        train[Z_T_COLS].values, train[Z_TP1_COLS].values,
        train["action_id"].values, train["delta_t"].values,
    )
    pred = oracle_enc.predict(
        eval_df[Z_T_COLS].values, eval_df["action_id"].values, eval_df["delta_t"].values,
    )
    results_k1["OracleEnc+Dyn"] = per_coord_r2(eval_df[DYN_TP1_COLS].values, pred)
    logger.info(f"  OracleEnc+Dyn mean R^2 (k=1): {results_k1['OracleEnc+Dyn']['mean']:.4f}")

    logger.info("Running MeanReversion predictor...")
    mr = MeanReversionPredictor(cfg)
    mr_preds = np.zeros((len(eval_df), NUM_DYNAMIC))
    for domain_name in eval_df["domain"].unique():
        mask = eval_df["domain"] == domain_name
        Z_t = eval_df.loc[mask, Z_T_COLS].values
        mr_preds[mask.values] = mr.predict(Z_t, domain_name, k=1)
    results_k1["MeanReversion"] = per_coord_r2(eval_df[DYN_TP1_COLS].values, mr_preds)
    logger.info(f"  MeanReversion mean R^2 (k=1): {results_k1['MeanReversion']['mean']:.4f}")

    logger.info("Training TF-IDF + Ridge...")
    tfidf_bl = TFIDFProbeBaseline(max_features=10000)
    tfidf_bl.fit(train["user_response"].tolist(), train[Z_TP1_COLS].values)
    tfidf_pred = tfidf_bl.predict(eval_df["user_response"].tolist())
    results_k1["TF-IDF+Ridge"] = per_coord_r2(eval_df[DYN_TP1_COLS].values, tfidf_pred)
    logger.info(f"  TF-IDF+Ridge mean R^2 (k=1): {results_k1['TF-IDF+Ridge']['mean']:.4f}")

    logger.info("Training ActionOnly baseline...")
    act = ActionOnlyBaseline(hidden=(64, 32), window=5, max_iter=500)
    act.fit(train["action_id"].values, train["delta_t"].values, train[Z_TP1_COLS].values)
    act_pred = act.predict(eval_df["action_id"].values, eval_df["delta_t"].values)
    results_k1["ActionOnly"] = per_coord_r2(eval_df[DYN_TP1_COLS].values, act_pred)
    logger.info(f"  ActionOnly mean R^2 (k=1): {results_k1['ActionOnly']['mean']:.4f}")

    # Variables shared with multi-step and OOD evaluation below.
    genwm_frozen_enc = None
    genwm_probe_in = None
    genwm_p95 = None
    genwm_name = f"GenWM({args.genwm_model.split('/')[-1]})"
    genwm = None
    if args.include_genwm:
        # Default LR: 5e-5 for GPT-2, 2e-5 for OPT (more prone to divergence)
        genwm_lr = args.genwm_lr
        if genwm_lr is None:
            genwm_lr = 2e-5 if "opt" in args.genwm_model.lower() else 5e-5
        genwm_paper_max_length = 512 if args.genwm_max_length == 512 else None
        genwm = GenWMBaseline(
            model_name=args.genwm_model,
            paper_max_length=genwm_paper_max_length,
            epochs=args.genwm_epochs,
            batch_size=8,
            lr=genwm_lr,
            gradient_accumulation_steps=4,
        )

        logger.info("  Preparing train/val/eval pairs...")
        train_inputs, train_targets = genwm.prepare_pairs_from_df(train)
        val_inputs, val_targets = genwm.prepare_pairs_from_df(val)
        eval_inputs, eval_targets = genwm.prepare_pairs_from_df(eval_df)
        logger.info(f"  Train pairs: {len(train_inputs)}, Val pairs: {len(val_inputs)}, "
                     f"Eval pairs: {len(eval_inputs)}")

        if args.genwm_checkpoint is not None:
            logger.info(f"Loading {genwm_name} from checkpoint: {args.genwm_checkpoint}")
            genwm.load_checkpoint(args.genwm_checkpoint)
        else:
            if args.genwm_internal_only:
                logger.error("--genwm-internal-only requires --genwm-checkpoint")
                sys.exit(1)
            logger.info(f"Training {genwm_name} baseline...")
            genwm.fit(train_inputs, train_targets, val_inputs, val_targets)
            # Save checkpoint for future eval-only runs
            ckpt_dir = data_dir / "runs" / f"genwm_ckpt_{args.genwm_model.split('/')[-1]}_seed{args.seed}"
            genwm.save_checkpoint(str(ckpt_dir))

        # prepare_pairs_from_df orders pairs by (episode_id, t); sort Z the same way
        train_sorted = train.sort_values(["episode_id", "t"])
        eval_sorted = eval_df.sort_values(["episode_id", "t"])
        train_Z = train_sorted[DYN_TP1_COLS].values
        eval_Z = eval_sorted[DYN_TP1_COLS].values

        assert eval_targets[0] == eval_sorted.iloc[0]["user_response"], \
            "Row alignment mismatch between prepare_pairs and sorted DataFrame"

        # Text-mediated pipeline: generate responses, then encode them with SimCSE
        gen_train_emb = None
        gen_eval_emb = None
        if not args.genwm_internal_only:
            logger.info(f"  Generating on eval set ({args.eval_split})...")
            eval_generated = genwm.generate(eval_inputs, seed=args.seed)
            logger.info("  Generating on train set (for in-distribution probe)...")
            train_generated = genwm.generate(train_inputs, seed=args.seed)

            genwm_p95, diag_metrics = genwm_diagnostics(eval_targets, eval_generated, logger)
            diagnostics["generation"] = diag_metrics

            # Cap generations at the 95th percentile of real response length
            eval_generated, n_te = truncate_texts(eval_generated, max_words=genwm_p95)
            train_generated, n_tt = truncate_texts(train_generated, max_words=genwm_p95)
            logger.info(
                f"  Truncated to {genwm_p95} words: "
                f"{n_te}/{len(eval_generated)} eval, "
                f"{n_tt}/{len(train_generated)} train"
            )

            # One SimCSE encoder, reused by the multi-step, OOD and data-efficiency evaluation
            logger.info("  Encoding texts with SimCSE...")
            genwm_frozen_enc = FrozenRepDynamics()
            gen_train_emb = genwm_frozen_enc.encode(train_generated)
            gen_eval_emb = genwm_frozen_enc.encode(eval_generated)
            real_eval_emb = genwm_frozen_enc.encode(eval_targets)

        genwm_probes = {}
        if not args.genwm_internal_only:
            from sklearn.metrics.pairwise import cosine_similarity as _cos_sim
            cos_sims = np.array([
                _cos_sim(gen_eval_emb[i:i+1], real_eval_emb[i:i+1])[0, 0]
                for i in range(len(gen_eval_emb))
            ])
            diagnostics["cosine_sim_gen_vs_real"] = {
                "mean": round(float(cos_sims.mean()), 4),
                "std": round(float(cos_sims.std()), 4),
            }
            logger.info(
                f"  Cosine sim (gen vs real): "
                f"mean={cos_sims.mean():.4f}, std={cos_sims.std():.4f}, "
                f"min={cos_sims.min():.4f}, max={cos_sims.max():.4f}"
            )

            from sklearn.linear_model import RidgeCV as _RidgeCV
            from sklearn.linear_model import Ridge as _Ridge

            # RidgeCV probe: fills the GenWM "k1", "multistep" and "ood" entries
            genwm_probe_in = _RidgeCV(alphas=RIDGE_ALPHAS, cv=5)
            genwm_probe_in.fit(gen_train_emb, train_Z)
            logger.info(f"  GenWM in-dist probe selected alpha={genwm_probe_in.alpha_}")
            pred_in = genwm_probe_in.predict(gen_eval_emb)
            results_k1[genwm_name] = per_coord_r2(eval_Z, pred_in)
            logger.info(
                f"  {genwm_name} in-dist probe R^2 (k=1): "
                f"{results_k1[genwm_name]['mean']:.4f}"
            )

            # One Ridge probe per alpha, in eval_multistep.py's output format
            genwm_detailed = {
                "encoding_r2": {},
                "multistep_r2": {},
                "embedding_space": {},
                "per_domain": {},
            }
            eval_domains = eval_sorted["domain"].values

            for alpha in RIDGE_ALPHAS:
                akey = f"alpha_{alpha}"
                probe = _Ridge(alpha=alpha)
                probe.fit(gen_train_emb, train_Z)
                genwm_probes[alpha] = probe

                pred_alpha = probe.predict(gen_eval_emb)
                genwm_detailed["encoding_r2"][akey] = per_coord_r2(eval_Z, pred_alpha)
                logger.info(
                    f"  {genwm_name} k=1 R^2 ({akey}): "
                    f"{genwm_detailed['encoding_r2'][akey]['mean']:.4f}"
                )

            for domain_name in sorted(eval_sorted["domain"].unique()):
                dom_mask = eval_domains == domain_name
                n_dom = int(dom_mask.sum())
                if n_dom < 5:
                    continue
                dom_result = {"n_windows": n_dom, "encoding_r2": {}, "multistep_r2": {}}
                for alpha in RIDGE_ALPHAS:
                    akey = f"alpha_{alpha}"
                    pred_dom = genwm_probes[alpha].predict(gen_eval_emb[dom_mask])
                    dom_result["encoding_r2"][akey] = per_coord_r2(eval_Z[dom_mask], pred_dom)
                genwm_detailed["per_domain"][domain_name] = dom_result
        else:
            logger.info("  Skipping text generation + SimCSE (--genwm-internal-only)")

    genwm_internal_probes = {}
    if args.genwm_internal_probe and args.include_genwm and genwm is not None:
        logger.info("\n=== GenWM Internal-Representation Probing (k=1) ===")
        logger.info("  Extracting hidden states on train set...")
        train_hidden = genwm.extract_hidden_states(train_inputs)
        logger.info(f"  Train hidden shape: {train_hidden.shape}")
        logger.info("  Extracting hidden states on eval set...")
        eval_hidden = genwm.extract_hidden_states(eval_inputs)
        logger.info(f"  Eval hidden shape: {eval_hidden.shape}")

        from sklearn.linear_model import Ridge as _Ridge_int

        genwm_internal["encoding_r2"] = {}
        for alpha in RIDGE_ALPHAS:
            akey = f"alpha_{alpha}"
            probe_int = _Ridge_int(alpha=alpha)
            probe_int.fit(train_hidden, train_Z)
            genwm_internal_probes[alpha] = probe_int

            pred_int = probe_int.predict(eval_hidden)
            genwm_internal["encoding_r2"][akey] = per_coord_r2(eval_Z, pred_int)
            logger.info(
                f"  {genwm_name} (internal) k=1 R^2 ({akey}): "
                f"{genwm_internal['encoding_r2'][akey]['mean']:.4f}"
            )

        # The "k1" entry reports the alpha that scores best on the eval split
        best_int_alpha = max(
            RIDGE_ALPHAS,
            key=lambda a: genwm_internal["encoding_r2"][f"alpha_{a}"]["mean"]
        )
        best_int_r2 = genwm_internal["encoding_r2"][f"alpha_{best_int_alpha}"]["mean"]
        results_k1[f"{genwm_name} (internal)"] = genwm_internal["encoding_r2"][f"alpha_{best_int_alpha}"]
        logger.info(f"  Best internal k=1: alpha={best_int_alpha}, R²={best_int_r2:+.4f}")

    print_results_table(results_k1, f"BASELINE RESULTS ({args.eval_split}, single-step k=1)")

    # Multi-step evaluation (k=1..K)
    logger.info(f"\nBuilding {K}-step windows for multi-step evaluation ({args.eval_split})...")
    eval_windows = build_multistep_windows(eval_df, K=K)
    logger.info(f"  {len(eval_windows)} evaluation windows")

    if len(eval_windows) < 10:
        logger.warning("Too few multi-step windows; skipping multi-step eval")
    else:
        for k_eval in range(1, K + 1):
            logger.info(f"Evaluating at horizon k={k_eval}...")

            oracle_targets = np.array([w["targets"][k_eval] for w in eval_windows])

            # OracleEnc+Dyn: autoregressive rollout
            oracle_preds = np.zeros((len(eval_windows), NUM_DYNAMIC))
            for i, w in enumerate(eval_windows):
                rollout = oracle_enc_rollout(
                    oracle_enc, w["Z_t"], w["actions"], w["time_gaps"], k_eval,
                )
                oracle_preds[i] = rollout[k_eval]
            results_multistep[f"OracleEnc+Dyn (k={k_eval})"] = per_coord_r2(
                oracle_targets, oracle_preds,
            )

            mr_preds_k = np.zeros((len(eval_windows), NUM_DYNAMIC))
            for i, w in enumerate(eval_windows):
                mr_preds_k[i] = mr.predict(w["Z_t"], w["domain"], k=k_eval)
            results_multistep[f"MeanReversion (k={k_eval})"] = per_coord_r2(
                oracle_targets, mr_preds_k,
            )

        # GenWM multi-step: generate k responses autoregressively in text, then
        # encode only the last one with SimCSE
        if args.include_genwm and genwm_probe_in is not None:
            logger.info(f"Running GenWM multi-step evaluation (k=1..{K})...")
            from sklearn.metrics.pairwise import cosine_similarity as _cos_ms

            for k_eval in range(1, K + 1):
                all_gen_emb, all_oracle_Z, all_real_emb, all_ms_domains = [], [], [], []

                for ep_id, ep_df in eval_df.groupby("episode_id"):
                    ep_df = ep_df.sort_values("t")
                    agents = ep_df["agent_utterance"].tolist()
                    users = ep_df["user_response"].tolist()
                    actions_list = ep_df["action_name"].tolist()
                    dts = ep_df["delta_t"].tolist()
                    T = len(ep_df)
                    ep_domain = ep_df.iloc[0]["domain"]

                    for start in range(T - k_eval):
                        rollout = genwm.generate_multistep(
                            agents, users, actions_list, dts,
                            start_t=start, K=k_eval,
                        )
                        y_hat = rollout[-1]
                        if not y_hat.strip():
                            y_hat = "."
                        if genwm_p95:
                            words = y_hat.split()
                            if len(words) > genwm_p95:
                                y_hat = " ".join(words[:genwm_p95])
                        emb = genwm_frozen_enc.encode([y_hat])[0]
                        all_gen_emb.append(emb)

                        oracle_row = ep_df.iloc[start + k_eval]
                        oracle_z = np.array([oracle_row[c] for c in DYN_T_COLS])
                        all_oracle_Z.append(oracle_z)

                        # The real response one turn after the generated one (Y_{t+k+1}),
                        # as stated under the paper's cosine-similarity table.
                        real_text = ep_df.iloc[start + k_eval]["user_response"]
                        real_emb = genwm_frozen_enc.encode([real_text])[0]
                        all_real_emb.append(real_emb)
                        all_ms_domains.append(ep_domain)

                gen_emb_arr = np.array(all_gen_emb)
                oracle_Z_arr = np.array(all_oracle_Z)
                real_emb_arr = np.array(all_real_emb)
                ms_domains_arr = np.array(all_ms_domains)

                # RidgeCV probe: the GenWM "multistep" entry
                decoded = genwm_probe_in.predict(gen_emb_arr)
                results_multistep[f"{genwm_name} (k={k_eval})"] = per_coord_r2(
                    oracle_Z_arr, decoded,
                )
                logger.info(
                    f"  {genwm_name} multi-step R^2 (k={k_eval}): "
                    f"{results_multistep[f'{genwm_name} (k={k_eval})']['mean']:.4f}"
                )

                # Embedding-space metrics, as in eval_multistep.py
                cos_vals = np.array([
                    _cos_ms(gen_emb_arr[i:i+1], real_emb_arr[i:i+1])[0, 0]
                    for i in range(len(gen_emb_arr))
                ])
                mse_vals = np.mean((gen_emb_arr - real_emb_arr) ** 2, axis=1)
                genwm_detailed["embedding_space"][f"k={k_eval}"] = {
                    "cosine_sim_mean": round(float(np.mean(cos_vals)), 4),
                    "cosine_sim_std": round(float(np.std(cos_vals)), 4),
                    "mse_mean": round(float(np.mean(mse_vals)), 6),
                }
                logger.info(
                    f"  Embedding space k={k_eval}: "
                    f"cos={np.mean(cos_vals):.4f}±{np.std(cos_vals):.4f}, "
                    f"mse={np.mean(mse_vals):.6f}"
                )

                for alpha in RIDGE_ALPHAS:
                    akey = f"alpha_{alpha}"
                    decoded_a = genwm_probes[alpha].predict(gen_emb_arr)
                    r2_a = per_coord_r2(oracle_Z_arr, decoded_a)
                    genwm_detailed["multistep_r2"].setdefault(akey, {})[f"k={k_eval}"] = r2_a

                    for domain_name in sorted(set(all_ms_domains)):
                        dom_mask = ms_domains_arr == domain_name
                        n_dom = int(dom_mask.sum())
                        if n_dom < 5:
                            continue
                        decoded_dom = genwm_probes[alpha].predict(gen_emb_arr[dom_mask])
                        r2_dom = per_coord_r2(oracle_Z_arr[dom_mask], decoded_dom)
                        dom_entry = genwm_detailed["per_domain"].setdefault(domain_name, {
                            "n_windows": n_dom, "encoding_r2": {}, "multistep_r2": {},
                        })
                        dom_entry["multistep_r2"].setdefault(akey, {})[f"k={k_eval}"] = r2_dom

                best_alpha_k = max(
                    RIDGE_ALPHAS,
                    key=lambda a: genwm_detailed["multistep_r2"][f"alpha_{a}"][f"k={k_eval}"]["mean"]
                )
                best_r2 = genwm_detailed["multistep_r2"][f"alpha_{best_alpha_k}"][f"k={k_eval}"]["mean"]
                logger.info(f"  Best alpha at k={k_eval}: {best_alpha_k} (R²={best_r2:+.4f})")

        if args.genwm_internal_probe and args.include_genwm and genwm is not None and genwm_internal_probes:
            logger.info(f"\nRunning GenWM internal multi-step probing (k=1..{K})...")
            genwm_internal["multistep_r2"] = {}

            for k_eval in range(1, K + 1):
                all_hidden_k, all_oracle_Z_k = [], []

                for ep_id, ep_df in eval_df.groupby("episode_id"):
                    ep_df = ep_df.sort_values("t")
                    agents = ep_df["agent_utterance"].tolist()
                    users = ep_df["user_response"].tolist()
                    actions_list = ep_df["action_name"].tolist()
                    dts = ep_df["delta_t"].tolist()
                    T = len(ep_df)

                    for start in range(T - k_eval):
                        hidden_states, _ = genwm.extract_hidden_states_multistep(
                            agents, users, actions_list, dts,
                            start_t=start, K=k_eval,
                        )
                        all_hidden_k.append(hidden_states[-1])

                        oracle_row = ep_df.iloc[start + k_eval]
                        oracle_z = np.array([oracle_row[c] for c in DYN_T_COLS])
                        all_oracle_Z_k.append(oracle_z)

                hidden_arr = np.array(all_hidden_k)
                oracle_Z_arr = np.array(all_oracle_Z_k)

                for alpha in RIDGE_ALPHAS:
                    akey = f"alpha_{alpha}"
                    decoded_int = genwm_internal_probes[alpha].predict(hidden_arr)
                    r2_int = per_coord_r2(oracle_Z_arr, decoded_int)
                    genwm_internal["multistep_r2"].setdefault(akey, {})[f"k={k_eval}"] = r2_int

                # The "multistep" entry reports the alpha that scores best on the eval split
                best_int_k = max(
                    RIDGE_ALPHAS,
                    key=lambda a: genwm_internal["multistep_r2"][f"alpha_{a}"][f"k={k_eval}"]["mean"]
                )
                best_int_r2_k = genwm_internal["multistep_r2"][f"alpha_{best_int_k}"][f"k={k_eval}"]["mean"]
                results_multistep[f"{genwm_name}-internal (k={k_eval})"] = (
                    genwm_internal["multistep_r2"][f"alpha_{best_int_k}"][f"k={k_eval}"]
                )
                logger.info(f"  {genwm_name} (internal) k={k_eval}: R²={best_int_r2_k:+.4f} (alpha={best_int_k})")

        print_results_table(
            results_multistep,
            f"BASELINE RESULTS ({args.eval_split}, multi-step k=1..{K})",
        )

    # OOD evaluation for GenWM
    results_ood = {}
    OOD_SPLITS = [
        "ood_paired_threshold", "ood_paired_delay", "ood_paired_noise",
        "ood_paired_rare", "ood_paired_family",
    ]
    if args.include_genwm and genwm_probe_in is not None and not args.skip_genwm_ood:
        logger.info("\n=== GenWM OOD Evaluation ===")
        for ood_split in OOD_SPLITS:
            ood_df = df[df["split_id"] == ood_split]
            if len(ood_df) == 0:
                logger.warning(f"  No data for {ood_split}, skipping")
                continue
            logger.info(f"  {ood_split}: {len(ood_df)} rows, {ood_df['episode_id'].nunique()} episodes")

            # Single-step OOD
            ood_inputs, ood_targets = genwm.prepare_pairs_from_df(ood_df)
            ood_generated = genwm.generate(ood_inputs)
            ood_generated, _ = truncate_texts(ood_generated, max_words=genwm_p95)
            ood_gen_emb = genwm_frozen_enc.encode(ood_generated)
            ood_sorted = ood_df.sort_values(["episode_id", "t"])
            ood_Z = ood_sorted[DYN_TP1_COLS].values
            ood_pred = genwm_probe_in.predict(ood_gen_emb)
            ood_r2 = per_coord_r2(ood_Z, ood_pred)
            results_ood[f"{genwm_name} {ood_split} (k=1)"] = ood_r2
            logger.info(f"    {ood_split} k=1 R^2: {ood_r2['mean']:.4f}")

            # Multi-step OOD at k=K. The paper's shift cells score the rollout against
            # Z_tp1 at row start+K, one turn past the horizon, as stated in its OOD
            # appendix; the aligned score uses Z_t at that row, as the ID rollouts do.
            # Both are reported.
            all_ood_emb, all_ood_Z, all_ood_Z_aligned = [], [], []
            for ep_id, ep_df in ood_df.groupby("episode_id"):
                ep_df = ep_df.sort_values("t")
                agents = ep_df["agent_utterance"].tolist()
                users = ep_df["user_response"].tolist()
                actions_list = ep_df["action_name"].tolist()
                dts = ep_df["delta_t"].tolist()
                T = len(ep_df)
                for start in range(T - K):
                    rollout = genwm.generate_multistep(
                        agents, users, actions_list, dts,
                        start_t=start, K=K,
                    )
                    y_hat = rollout[-1]
                    if not y_hat.strip():
                        y_hat = "."
                    if genwm_p95:
                        words = y_hat.split()
                        if len(words) > genwm_p95:
                            y_hat = " ".join(words[:genwm_p95])
                    emb = genwm_frozen_enc.encode([y_hat])[0]
                    all_ood_emb.append(emb)
                    oracle_row = ep_df.iloc[start + K]
                    all_ood_Z.append(np.array([oracle_row[c] for c in DYN_TP1_COLS]))
                    all_ood_Z_aligned.append(np.array([oracle_row[c] for c in DYN_T_COLS]))

            if all_ood_emb:
                ood_emb_arr = np.array(all_ood_emb)
                ood_Z_arr = np.array(all_ood_Z)
                decoded = genwm_probe_in.predict(ood_emb_arr)
                ood_ms_r2 = per_coord_r2(ood_Z_arr, decoded)
                results_ood[f"{genwm_name} {ood_split} (k={K})"] = ood_ms_r2
                ood_ms_aligned = per_coord_r2(np.array(all_ood_Z_aligned), decoded)
                results_ood[f"{genwm_name} {ood_split} (k={K}, aligned)"] = ood_ms_aligned
                logger.info(
                    f"    {ood_split} k={K} R^2: {ood_ms_r2['mean']:.4f} "
                    f"(aligned: {ood_ms_aligned['mean']:.4f})"
                )

        if results_ood:
            print_results_table(results_ood, f"GenWM OOD RESULTS (k=1 and k={K})")

    if args.genwm_internal_probe and args.include_genwm and genwm is not None \
            and genwm_internal_probes and not args.skip_genwm_ood:
        logger.info("\n=== GenWM Internal OOD Probing ===")
        genwm_internal["ood"] = {}
        for ood_split in OOD_SPLITS:
            ood_df = df[df["split_id"] == ood_split]
            if len(ood_df) == 0:
                continue
            logger.info(f"  {ood_split}: extracting hidden states...")

            # Single-step OOD internal probing
            ood_inputs_int, _ = genwm.prepare_pairs_from_df(ood_df)
            ood_hidden = genwm.extract_hidden_states(ood_inputs_int)
            ood_sorted = ood_df.sort_values(["episode_id", "t"])
            ood_Z_int = ood_sorted[DYN_TP1_COLS].values

            best_int_ood_alpha = max(
                RIDGE_ALPHAS,
                key=lambda a: genwm_internal.get("encoding_r2", {}).get(f"alpha_{a}", {}).get("mean", -999)
            )
            ood_pred_int = genwm_internal_probes[best_int_ood_alpha].predict(ood_hidden)
            ood_int_r2 = per_coord_r2(ood_Z_int, ood_pred_int)
            results_ood[f"{genwm_name}-internal {ood_split} (k=1)"] = ood_int_r2
            genwm_internal["ood"][f"{ood_split}_k1"] = ood_int_r2
            logger.info(f"    {ood_split} internal k=1 R^2: {ood_int_r2['mean']:.4f}")

            # Multi-step OOD internal probing at k=K
            all_ood_hidden, all_ood_Z_int, all_ood_Z_int_aligned = [], [], []
            for ep_id, ep_df_ood in ood_df.groupby("episode_id"):
                ep_df_ood = ep_df_ood.sort_values("t")
                agents = ep_df_ood["agent_utterance"].tolist()
                users = ep_df_ood["user_response"].tolist()
                actions_list = ep_df_ood["action_name"].tolist()
                dts = ep_df_ood["delta_t"].tolist()
                T = len(ep_df_ood)
                for start in range(T - K):
                    hidden_states, _ = genwm.extract_hidden_states_multistep(
                        agents, users, actions_list, dts,
                        start_t=start, K=K,
                    )
                    all_ood_hidden.append(hidden_states[-1])
                    # Both targets, as in the text-decoded OOD rollout above
                    oracle_row = ep_df_ood.iloc[start + K]
                    all_ood_Z_int.append(np.array([oracle_row[c] for c in DYN_TP1_COLS]))
                    all_ood_Z_int_aligned.append(np.array([oracle_row[c] for c in DYN_T_COLS]))

            if all_ood_hidden:
                ood_hidden_arr = np.array(all_ood_hidden)
                ood_Z_int_arr = np.array(all_ood_Z_int)
                ood_decoded_int = genwm_internal_probes[best_int_ood_alpha].predict(ood_hidden_arr)
                ood_int_ms_r2 = per_coord_r2(ood_Z_int_arr, ood_decoded_int)
                results_ood[f"{genwm_name}-internal {ood_split} (k={K})"] = ood_int_ms_r2
                genwm_internal["ood"][f"{ood_split}_k{K}"] = ood_int_ms_r2
                ood_int_ms_aligned = per_coord_r2(np.array(all_ood_Z_int_aligned), ood_decoded_int)
                results_ood[f"{genwm_name}-internal {ood_split} (k={K}, aligned)"] = ood_int_ms_aligned
                genwm_internal["ood"][f"{ood_split}_k{K}_aligned"] = ood_int_ms_aligned
                logger.info(
                    f"    {ood_split} internal k={K} R^2: {ood_int_ms_r2['mean']:.4f} "
                    f"(aligned: {ood_int_ms_aligned['mean']:.4f})"
                )

        if genwm_internal.get("ood"):
            print_results_table(
                {k: v for k, v in results_ood.items() if "internal" in k},
                "GenWM INTERNAL OOD RESULTS"
            )

    # Data-efficiency ablation for GenWM
    results_data_eff = {}
    if args.include_genwm and args.data_fractions is not None:
        fractions = [float(f) for f in args.data_fractions.split(",")]
        logger.info(f"\n=== GenWM Data-Efficiency Ablation: fractions={fractions} ===")

        train_episodes = sorted(train["episode_id"].unique())
        rng = np.random.RandomState(42)

        for frac in fractions:
            n_use = max(1, int(len(train_episodes) * frac))
            use_eps = rng.choice(train_episodes, size=n_use, replace=False)
            train_frac = train[train["episode_id"].isin(use_eps)]
            logger.info(
                f"  frac={frac:.2f}: {n_use} episodes, "
                f"{len(train_frac)} transitions"
            )

            genwm_frac = GenWMBaseline(
                model_name=args.genwm_model,
                paper_max_length=genwm_paper_max_length,
                epochs=args.genwm_epochs,
                batch_size=4,
                lr=genwm_lr,
                gradient_accumulation_steps=2,
            )
            frac_train_inputs, frac_train_targets = genwm_frac.prepare_pairs_from_df(train_frac)
            genwm_frac.fit(frac_train_inputs, frac_train_targets)

            frac_eval_generated = genwm_frac.generate(eval_inputs)
            frac_eval_generated, _ = truncate_texts(frac_eval_generated, max_words=genwm_p95)
            frac_gen_emb = genwm_frozen_enc.encode(frac_eval_generated)

            # Also generate on frac train for in-dist probe
            frac_train_generated = genwm_frac.generate(frac_train_inputs)
            frac_train_generated, _ = truncate_texts(frac_train_generated, max_words=genwm_p95)
            frac_gen_train_emb = genwm_frozen_enc.encode(frac_train_generated)

            frac_train_sorted = train_frac.sort_values(["episode_id", "t"])
            frac_train_Z = frac_train_sorted[DYN_TP1_COLS].values

            from sklearn.linear_model import RidgeCV as _RidgeCV_frac
            frac_probe = _RidgeCV_frac(alphas=RIDGE_ALPHAS, cv=5)
            frac_probe.fit(frac_gen_train_emb, frac_train_Z)
            logger.info(f"    frac={frac:.2f} probe alpha={frac_probe.alpha_}")
            frac_pred = frac_probe.predict(frac_gen_emb)
            frac_r2 = per_coord_r2(eval_Z, frac_pred)
            results_data_eff[f"{genwm_name} frac={frac:.2f}"] = frac_r2
            logger.info(f"    frac={frac:.2f} R^2: {frac_r2['mean']:.4f}")

        if results_data_eff:
            print_results_table(results_data_eff, f"GenWM DATA-EFFICIENCY ABLATION ({args.eval_split}, k=1)")

    import json
    from datetime import datetime

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Build a short tag for the run, e.g. "gpt2_ep3_seed42", "opt-125m_ep3_frac_seed42" or "seed42"
    run_tag_parts = []
    if args.include_genwm:
        run_tag_parts.append(args.genwm_model.split("/")[-1])
        run_tag_parts.append(f"ep{args.genwm_epochs}")
    if args.data_fractions:
        run_tag_parts.append("frac")
    run_tag_parts.append(f"seed{args.seed}")
    run_tag = "_".join(run_tag_parts) if run_tag_parts else "baselines"

    run_config = {
        "timestamp": ts,
        "run_tag": run_tag,
        "seed": args.seed,
        "eval_split": args.eval_split,
        "genwm_model": args.genwm_model if args.include_genwm else None,
        "genwm_epochs": args.genwm_epochs if args.include_genwm else None,
        "genwm_checkpoint": args.genwm_checkpoint,
        "K": K,
        "data_fractions": args.data_fractions,
        "include_genwm": args.include_genwm,
        "genwm_internal_probe": args.genwm_internal_probe,
        "genwm_internal_only": args.genwm_internal_only,
    }

    all_results = {
        "run_config": run_config,
        "diagnostics": diagnostics,
        "k1": results_k1,
        "multistep": results_multistep,
        "ood": results_ood,
        "data_efficiency": results_data_eff,
        "genwm_detailed": genwm_detailed,
        "genwm_internal": genwm_internal,
    }

    # Timestamped results directory: <data-dir>/runs/<ts>_<tag>/
    runs_dir = data_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    run_dir = runs_dir / f"{ts}_{run_tag}"
    run_dir.mkdir(exist_ok=True)

    json_path = run_dir / "baseline_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"Saved results to {json_path}")

    summary_lines = [
        "",
        "=" * 60,
        "  EXPERIMENT SUMMARY",
        "=" * 60,
        f"  Run       : {ts}_{run_tag}",
        f"  Model     : {run_config['genwm_model'] or 'N/A'}",
        f"  Epochs    : {run_config['genwm_epochs'] or 'N/A'}",
        f"  K         : {K}",
    ]

    if diagnostics.get("generation"):
        g = diagnostics["generation"]
        summary_lines += [
            "",
            "  --- Generation Quality ---",
            f"  Words (real):  mean={g['real_words_mean']}, p95={g['real_words_p95']}",
            f"  Words (gen):   mean={g['gen_words_mean']}, p95={g['gen_words_p95']}",
            f"  Empty:         {g['empty_generations']}/{g['total_generations']}",
        ]
    if diagnostics.get("cosine_sim_gen_vs_real"):
        c = diagnostics["cosine_sim_gen_vs_real"]
        summary_lines.append(f"  Cosine sim:    mean={c['mean']}, std={c['std']}")

    summary_lines += ["", "  --- R2 Results (mean across coords) ---"]
    for name, r2s in sorted(results_k1.items(), key=lambda x: -x[1]["mean"]):
        summary_lines.append(f"  {name:<30s}  k=1: {r2s['mean']:+.4f}")

    if results_multistep:
        summary_lines.append("")
        genwm_ms = {k: v for k, v in results_multistep.items() if "GenWM" in k}
        other_ms = {k: v for k, v in results_multistep.items() if "GenWM" not in k}
        for name, r2s in sorted(other_ms.items(), key=lambda x: -x[1]["mean"]):
            summary_lines.append(f"  {name:<30s}  {r2s['mean']:+.4f}")
        for name, r2s in sorted(genwm_ms.items(), key=lambda x: -x[1]["mean"]):
            summary_lines.append(f"  {name:<30s}  {r2s['mean']:+.4f}")

    if results_ood:
        summary_lines += ["", "  --- OOD R2 ---"]
        for name, r2s in sorted(results_ood.items(), key=lambda x: -x[1]["mean"]):
            summary_lines.append(f"  {name:<35s}  {r2s['mean']:+.4f}")

    if results_data_eff:
        summary_lines += ["", "  --- Data Efficiency ---"]
        for name, r2s in sorted(results_data_eff.items()):
            summary_lines.append(f"  {name:<30s}  {r2s['mean']:+.4f}")

    summary_lines.append("=" * 60)
    summary_text = "\n".join(summary_lines)
    print(summary_text)

    summary_path = run_dir / "baseline_summary.txt"
    with open(summary_path, "w") as f:
        f.write(summary_text + "\n")
    logger.info(f"Saved summary to {summary_path}")
    logger.info(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
