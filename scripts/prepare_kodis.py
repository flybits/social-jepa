#!/usr/bin/env python
r"""Prepare KODIS data for Social-JEPA evaluation.

Reads the KODIS-EN CSV, parses the chat transcripts, drops negotiations with
fewer than --min-turns turns (and, with --human-only, those with an AI
participant), splits the rest into train/val/test stratified by Outcome, and
saves a parquet file.

Usage:
    python scripts/prepare_kodis.py

    # Custom paths / options:
    python scripts/prepare_kodis.py \
        --input "data/KODIS/KODIS-EN.xlsx - Sheet1.csv" \
        --output data/KODIS/kodis_negotiations.parquet \
        --min-turns 4
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.kodis import (
    SVI_COLS,
    DFH_COLS,
    parse_chat,
    _safe_bool,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("prepare_kodis")


def main():
    parser = argparse.ArgumentParser(description="Prepare KODIS data")
    parser.add_argument(
        "--input",
        default=str(ROOT / "data" / "KODIS" / "KODIS-EN.xlsx - Sheet1.csv"),
        help="Path to raw KODIS CSV",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "data" / "KODIS" / "kodis_negotiations.parquet"),
        help="Output parquet path",
    )
    parser.add_argument(
        "--min-turns", type=int, default=4,
        help="Minimum turns per negotiation (default: 4)",
    )
    parser.add_argument(
        "--human-only", action="store_true",
        help="Filter to Human-Human negotiations only",
    )
    parser.add_argument(
        "--test-frac", type=float, default=0.15,
        help="Test split fraction (default: 0.15)",
    )
    parser.add_argument(
        "--val-frac", type=float, default=0.15,
        help="Validation split fraction (default: 0.15)",
    )
    parser.add_argument(
        "--seed", type=int, default=2026,
        help="Random seed for splitting (default: 2026)",
    )
    args = parser.parse_args()

    csv_path = Path(args.input)
    if not csv_path.exists():
        logger.error(f"Input not found: {csv_path}")
        sys.exit(1)

    logger.info(f"Loading CSV from {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"Raw data: {len(df)} rows, {len(df.columns)} columns")

    df["_turn_count"] = df["formattedChat"].apply(
        lambda x: len(parse_chat(str(x) if pd.notna(x) else ""))
    )

    n_before = len(df)
    df = df[df["_turn_count"] >= args.min_turns]
    logger.info(
        f"Filtered: {n_before} -> {len(df)} "
        f"(dropped {n_before - len(df)} with < {args.min_turns} turns)"
    )

    if args.human_only:
        n_before = len(df)
        df = df[
            (~_safe_bool_series(df["buyer_is_AI"]))
            & (~_safe_bool_series(df["seller_is_AI"]))
        ]
        logger.info(
            f"Human-only filter: {n_before} -> {len(df)} "
            f"(dropped {n_before - len(df)} with AI participants)"
        )

    df = df.reset_index(drop=True)
    df["negotiation_id"] = [f"kodis_{i}" for i in range(len(df))]

    outcomes = df["Outcome"].values
    sss_test = StratifiedShuffleSplit(
        n_splits=1, test_size=args.test_frac, random_state=args.seed,
    )
    train_val_idx, test_idx = next(sss_test.split(df, outcomes))

    # Rescale so the val split is --val-frac of the whole dataset, not of train+val.
    val_frac_of_trainval = args.val_frac / (1.0 - args.test_frac)
    sss_val = StratifiedShuffleSplit(
        n_splits=1, test_size=val_frac_of_trainval, random_state=args.seed + 1,
    )
    df_trainval = df.iloc[train_val_idx]
    train_sub_idx, val_sub_idx = next(sss_val.split(
        df_trainval, outcomes[train_val_idx],
    ))
    train_idx = train_val_idx[train_sub_idx]
    val_idx = train_val_idx[val_sub_idx]

    df.loc[df.index[train_idx], "split"] = "train"
    df.loc[df.index[val_idx], "split"] = "val"
    df.loc[df.index[test_idx], "split"] = "test"

    logger.info("\nSplit distribution:")
    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split]
        n_res = (split_df["Outcome"] == "Resolution").sum()
        n_imp = (split_df["Outcome"] == "Impass").sum()
        logger.info(
            f"  {split:5s}: {len(split_df):5d} negotiations "
            f"(Resolution={n_res}, Impass={n_imp}, "
            f"res_rate={n_res / len(split_df):.1%})"
        )

    tc = df["_turn_count"]
    logger.info(
        f"\nTurn statistics: mean={tc.mean():.1f}, median={tc.median():.0f}, "
        f"min={tc.min()}, max={tc.max()}"
    )

    n_hh = ((~_safe_bool_series(df["buyer_is_AI"])) & (~_safe_bool_series(df["seller_is_AI"]))).sum()
    logger.info(f"Human-Human: {n_hh}/{len(df)} ({n_hh/len(df):.1%})")

    for prefix in ["b", "s"]:
        for col in SVI_COLS + DFH_COLS:
            full_col = f"{prefix}_{col}"
            if full_col in df.columns:
                n_valid = df[full_col].notna().sum()
                logger.info(f"  {full_col}: {n_valid}/{len(df)} valid ({n_valid/len(df):.0%})")

    keep_cols = [
        "negotiation_id", "formattedChat", "Outcome",
        "buyer_is_AI", "seller_is_AI",
        "s_points", "b_points", "joint_points", "Integrative_Potential",
        "split", "_turn_count",
    ]
    for prefix in ["b", "s"]:
        for col in SVI_COLS + DFH_COLS:
            full_col = f"{prefix}_{col}"
            if full_col in df.columns:
                keep_cols.append(full_col)

    keep_cols = [c for c in keep_cols if c in df.columns]
    df_out = df[keep_cols].copy()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(output_path, index=False)
    logger.info(f"\nSaved {len(df_out)} negotiations to {output_path}")
    logger.info(f"File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")


def _safe_bool_series(series: pd.Series) -> pd.Series:
    """Convert a pandas Series to boolean, handling various truthy/falsy values."""
    return series.apply(lambda x: _safe_bool(x))


if __name__ == "__main__":
    main()
