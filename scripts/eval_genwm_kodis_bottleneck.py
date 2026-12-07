#!/usr/bin/env python
"""GenWM-on-KODIS bottleneck evaluation.

For each KODIS decision point we extract two GenWM-derived representations:
  - internal:       last-layer hidden state at index L-1, where L is the
                    row's real-token count (attention_mask.sum()); bypasses
                    text generation. Each batch (--genwm-batch-size) is
                    left-padded to its longest row, M tokens, so this is the
                    final input token only when L = M; for M/2 < L < M it is
                    an earlier real token, and for L <= M/2 it is padding.
  - text-rendered:  SimCSE-RoBERTa-Large encoding of GenWM's generated
                    response.

Both are probed for SVI / DFH trait recovery over confound features from
the same builder as eval_kodis.py (build_confound_features). Unlike
eval_kodis.py, decision points come from human-human negotiations only,
probes fit on the train split alone (not train + val), and both sides are
subsampled (--max-decision-points).

KODIS lacks LID-Bench's action labels and time-deltas, so GenWM is
conditioned on a fixed neutral action (Clarify) and ``dt = 1.0``.

Usage:
    python scripts/eval_genwm_kodis_bottleneck.py \\
        --kodis-data data/KODIS/kodis_negotiations.parquet \\
        --genwm-checkpoint path/to/genwm_ckpt_gpt2_seed42 \\
        --genwm-model openai-community/gpt2 \\
        --output results/genwm_kodis_bottleneck_gpt2_seed42.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.baselines import GenWMBaseline
from social_jepa.kodis import (
    DFH_COLS,
    SVI_COLS,
    KODISDecisionPoint,
    build_confound_features,
    evaluate_all_methods,
    extract_decision_points,
    load_kodis_from_parquet,
)
from social_jepa.real_data_eval import encode_with_simcse
from social_jepa.utils import resolve_device


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_genwm_kodis_bottleneck")

# KODIS has neither LID-Bench action labels nor time-gap measurements; we use a
# fixed neutral action and dt. "Clarify" is among the most semantically
# neutral LID-Bench actions and was present in the GenWM training distribution.
NEUTRAL_ACTION = "Clarify"
NEUTRAL_DT = 1.0


@dataclass
class _SimCSEInput:
    """Adapter so encode_with_simcse() (which expects objects with a
    .history_text attribute) can encode arbitrary text."""
    history_text: str


def build_genwm_input(history_text: str) -> str:
    """Format a KODIS history into GenWM's input format.

    Pattern: ``[ACTION: <a>] [DT: <dt>] <history> [SEP] ``
    Matches GenWMBaseline.format_input output but accepts a pre-built
    history string (KODIS exposes turns as cumulative text rather than
    separate agent/user lists).
    """
    prefix = GenWMBaseline.PREFIX_FMT.format(
        action=NEUTRAL_ACTION, dt=NEUTRAL_DT,
    )
    return prefix + history_text + GenWMBaseline.SEP


def split_points_by_negotiation_split(
    points: Sequence[KODISDecisionPoint],
    split_lookup: dict,
    target_split: str,
) -> List[KODISDecisionPoint]:
    return [p for p in points if split_lookup.get(p.negotiation_id) == target_split]


def subsample(
    points: List[KODISDecisionPoint],
    cap: int,
    rng: np.random.Generator,
) -> List[KODISDecisionPoint]:
    if cap <= 0 or len(points) <= cap:
        return points
    idx = rng.choice(len(points), cap, replace=False)
    return [points[int(i)] for i in sorted(idx)]


def report_bottleneck_gap(
    trait_results: dict,
) -> dict:
    """Compute the internal-vs-text-rendered gap for every trait."""
    all_traits = SVI_COLS + DFH_COLS
    summary = {}

    logger.info(
        "\n=== Bottleneck Gap (Internal - Text-Rendered) on KODIS trait recovery ==="
    )
    logger.info(
        f"  {'Trait':<28} {'Internal':>10} {'Text-Rend':>10} {'Gap':>10}"
    )
    for trait in all_traits:
        internal = trait_results.get("genwm_internal", {}).get(trait)
        rendered = trait_results.get("genwm_text_rendered", {}).get(trait)
        if internal is None or rendered is None:
            continue
        i_dr2 = float(getattr(internal, "delta_r2", float("nan")))
        t_dr2 = float(getattr(rendered, "delta_r2", float("nan")))
        gap = i_dr2 - t_dr2
        summary[trait] = {"internal": i_dr2, "text_rendered": t_dr2, "gap": gap}
        logger.info(f"  {trait:<28} {i_dr2:+.4f} {t_dr2:+.4f}    {gap:+.4f}")

    logger.info(
        "gap = internal dR2 - text-rendered dR2."
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kodis-data", type=Path, required=True,
        help="Path to KODIS parquet file.",
    )
    parser.add_argument(
        "--genwm-checkpoint", type=Path, required=True,
        help="Directory containing the fine-tuned GenWM (model.pt + tokenizer).",
    )
    parser.add_argument(
        "--genwm-model", type=str, default="openai-community/gpt2",
        help="Base HF model name matching the checkpoint.",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Device for SimCSE re-encoding: auto, cpu, cuda, or mps. 'auto' picks cuda "
             "if available else cpu. GenWM itself runs on cuda if available, else cpu.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/genwm_kodis_bottleneck.json"),
    )
    parser.add_argument(
        "--max-decision-points", type=int, default=2000,
        help="Cap on training-side decision points; test side caps at 1/4 of this.",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=64,
        help="Generation length per decision point. 64 is enough for a "
             "single reply; longer values quadratically increase compute.",
    )
    parser.add_argument(
        "--genwm-batch-size", type=int, default=8,
        help="Batch size for GenWM hidden-state extraction and generation.",
    )
    parser.add_argument(
        "--simcse-batch-size", type=int, default=16,
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=500,
        help="Bootstrap iterations for confidence intervals in evaluate_all_methods.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    rng = np.random.default_rng(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading KODIS from {args.kodis_data} ...")
    negotiations = load_kodis_from_parquet(str(args.kodis_data))
    human_negs = [n for n in negotiations if n.is_human_human]
    logger.info(
        f"  {len(negotiations)} negotiations -> "
        f"{len(human_negs)} human-human"
    )

    split_lookup = {n.negotiation_id: n.split for n in human_negs}
    points_all = extract_decision_points(human_negs, min_turn=2)

    points_train_full = split_points_by_negotiation_split(
        points_all, split_lookup, "train",
    )
    points_test_full = split_points_by_negotiation_split(
        points_all, split_lookup, "test",
    )
    if not points_test_full:  # no 'test' split: try 'val', then a random holdout
        points_test_full = split_points_by_negotiation_split(
            points_all, split_lookup, "val",
        )
    if not points_test_full:
        # Seeded random 20% holdout by negotiation_id.
        unique_negs = sorted({p.negotiation_id for p in points_all})
        rng_split = np.random.default_rng(args.seed + 1)
        held = set(rng_split.choice(
            unique_negs,
            max(1, int(0.2 * len(unique_negs))),
            replace=False,
        ).tolist())
        points_test_full = [p for p in points_all if p.negotiation_id in held]
        points_train_full = [p for p in points_all if p.negotiation_id not in held]
        logger.warning(
            f"  No 'test'/'val' split; using random 20% holdout: "
            f"{len(points_test_full)} test points."
        )

    points_train = subsample(points_train_full, args.max_decision_points, rng)
    points_test = subsample(
        points_test_full, max(1, args.max_decision_points // 4), rng,
    )
    logger.info(
        f"Decision points: train={len(points_train)} (of {len(points_train_full)}), "
        f"test={len(points_test)} (of {len(points_test_full)})"
    )

    inputs_train = [build_genwm_input(p.history_text) for p in points_train]
    inputs_test = [build_genwm_input(p.history_text) for p in points_test]

    logger.info(
        f"Loading GenWM ({args.genwm_model}) "
        f"from {args.genwm_checkpoint} ..."
    )
    genwm = GenWMBaseline(model_name=args.genwm_model)
    genwm.load_checkpoint(str(args.genwm_checkpoint))

    logger.info("Extracting internal hidden states (train) ...")
    t0 = time.time()
    h_train = genwm.extract_hidden_states(
        inputs_train, batch_size=args.genwm_batch_size,
    )
    logger.info(
        f"  shape={h_train.shape}, took {time.time() - t0:.1f}s"
    )

    logger.info("Extracting internal hidden states (test) ...")
    h_test = genwm.extract_hidden_states(
        inputs_test, batch_size=args.genwm_batch_size,
    )
    logger.info(f"  shape={h_test.shape}")

    logger.info("Generating text (train) ...")
    t0 = time.time()
    y_train = genwm.generate(
        inputs_train,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.genwm_batch_size,
        seed=args.seed,
    )
    logger.info(
        f"  generated {len(y_train)} responses in {time.time() - t0:.1f}s"
    )

    logger.info("Generating text (test) ...")
    y_test = genwm.generate(
        inputs_test,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.genwm_batch_size,
        seed=args.seed,
    )

    # Free the GenWM model to make room for SimCSE
    del genwm
    try:
        import torch as _torch
        _torch.cuda.empty_cache()
    except Exception:
        pass

    logger.info("Encoding generated text with SimCSE-RoBERTa-Large ...")
    t0 = time.time()
    s_train = encode_with_simcse(
        [_SimCSEInput(history_text=y) for y in y_train],
        device=args.device,
        batch_size=args.simcse_batch_size,
    )
    s_test = encode_with_simcse(
        [_SimCSEInput(history_text=y) for y in y_test],
        device=args.device,
        batch_size=args.simcse_batch_size,
    )
    logger.info(
        f"  internal dim={h_train.shape[1]}, simcse dim={s_train.shape[1]}, "
        f"simcse encoding took {time.time() - t0:.1f}s"
    )

    logger.info("Building confound features (TF-IDF + metadata) ...")
    X_conf_train, tfidf = build_confound_features(
        points_train, fit_tfidf=True,
    )
    X_conf_test, _ = build_confound_features(
        points_test, tfidf=tfidf, fit_tfidf=False,
    )
    logger.info(
        f"  confound dim: train={X_conf_train.shape}, test={X_conf_test.shape}"
    )

    feature_sets_train = {
        "genwm_internal": h_train.astype(np.float32),
        "genwm_text_rendered": s_train.astype(np.float32),
    }
    feature_sets_test = {
        "genwm_internal": h_test.astype(np.float32),
        "genwm_text_rendered": s_test.astype(np.float32),
    }

    logger.info("Running trait-recovery probes ...")
    trait_results = evaluate_all_methods(
        points_train=points_train,
        points_test=points_test,
        X_confound_train=X_conf_train,
        X_confound_test=X_conf_test,
        feature_sets_train=feature_sets_train,
        feature_sets_test=feature_sets_test,
        n_bootstrap=args.n_bootstrap,
        human_only_traits=True,
    )

    bottleneck_summary = report_bottleneck_gap(trait_results)

    out = {
        "config": {
            "kodis_data": str(args.kodis_data),
            "genwm_checkpoint": str(args.genwm_checkpoint),
            "genwm_model": args.genwm_model,
            "max_decision_points": args.max_decision_points,
            "max_new_tokens": args.max_new_tokens,
            "neutral_action": NEUTRAL_ACTION,
            "neutral_dt": NEUTRAL_DT,
            "seed": args.seed,
        },
        "n_train": len(points_train),
        "n_test": len(points_test),
        "internal_dim": int(h_train.shape[1]),
        "simcse_dim": int(s_train.shape[1]),
        "bottleneck_gap_per_trait": bottleneck_summary,
        "trait_results": {
            method: {
                trait: {
                    k: float(v) if isinstance(v, (int, float, np.floating)) else v
                    for k, v in vars(res).items()
                }
                for trait, res in trait_dict.items()
            }
            for method, trait_dict in trait_results.items()
        },
    }

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2, default=str)
    logger.info(f"Saved full results to {args.output}")


if __name__ == "__main__":
    main()
