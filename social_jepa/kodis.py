"""KODIS real-data evaluation: parsing, features, and trait-recovery scoring.

Trait recovery is the gain in R² over a confound-only baseline when
predicting each SVI / DFH trait; CIs are cluster-bootstrapped by
negotiation_id.

Data flow:
  prepare_kodis.py -> kodis_negotiations.parquet -> eval_kodis.py -> JSON
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from social_jepa.real_data_eval import (
    ContinuousEvalResult,
    align_feature_dims,
    evaluate_continuous_method,
    _fit_continuous_confound,
)

logger = logging.getLogger("social_jepa.kodis")

# SVI/DFH columns for buyer and seller
SVI_COLS = ["SVI_instrumental", "SVI_self", "SVI_process", "SVI_relationship"]
DFH_COLS = ["Dignity", "Face", "Honor"]

SVI_TO_LID_MAPPING = {
    "SVI_relationship": "trust",
    "Honor": "resistance",
    "SVI_process": "arousal",
    "SVI_instrumental": "load",
}

# Chat line pattern: "<timestamp|nan> <Buyer|Seller>: <text>"
_CHAT_LINE_RE = re.compile(r"^(\d+|nan)\s+(Buyer|Seller):\s*(.*)$")


@dataclass
class KODISTurn:
    """Single turn in a KODIS negotiation."""
    speaker: str          # "Buyer" or "Seller"
    text: str
    timestamp: float      # Unix timestamp (0.0 if nan)
    turn_idx: int


@dataclass
class KODISNegotiation:
    """One buyer-seller negotiation from the KODIS dataset."""
    negotiation_id: str
    turns: List[KODISTurn]
    buyer_is_ai: bool
    seller_is_ai: bool
    # SVI scores (4 dims x 2 parties)
    b_svi: Dict[str, float] = field(default_factory=dict)
    s_svi: Dict[str, float] = field(default_factory=dict)
    # Dignity/Face/Honor (3 dims x 2 parties)
    b_dfh: Dict[str, float] = field(default_factory=dict)
    s_dfh: Dict[str, float] = field(default_factory=dict)
    split: str = ""

    @property
    def is_human_human(self) -> bool:
        return not self.buyer_is_ai and not self.seller_is_ai

    def get_traits_for_speaker(self, speaker: str) -> Dict[str, float]:
        """Return SVI + DFH traits for the given speaker."""
        if speaker == "Buyer":
            return {**{k: self.b_svi.get(k, float("nan")) for k in SVI_COLS},
                    **{k: self.b_dfh.get(k, float("nan")) for k in DFH_COLS}}
        else:
            return {**{k: self.s_svi.get(k, float("nan")) for k in SVI_COLS},
                    **{k: self.s_dfh.get(k, float("nan")) for k in DFH_COLS}}


def parse_chat(formatted_chat: str) -> List[KODISTurn]:
    """Parse KODIS chat format into turns.

    Format: '<unix_ts|nan> <Buyer|Seller>: <text>' per line.
    Non-matching lines continue the previous turn's message; any before
    the first turn are dropped.
    """
    if not isinstance(formatted_chat, str) or not formatted_chat.strip():
        return []

    turns: List[KODISTurn] = []
    for line in formatted_chat.split("\n"):
        line = line.strip()
        if not line:
            continue

        m = _CHAT_LINE_RE.match(line)
        if m:
            ts_str, speaker, text = m.groups()
            ts = 0.0 if ts_str == "nan" else float(ts_str)
            turns.append(KODISTurn(
                speaker=speaker,
                text=text.strip(),
                timestamp=ts,
                turn_idx=len(turns),
            ))
        elif turns:
            turns[-1].text += " " + line

    return turns


def _safe_float(val) -> float:
    """Convert to float, returning NaN for missing/empty values."""
    try:
        f = float(val)
        return f
    except (ValueError, TypeError):
        return float("nan")


def _safe_bool(val) -> bool:
    """Parse a bool, a number (NaN is False) or a string ("true", "1", "yes")."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val) and not math.isnan(val)
    s = str(val).strip().lower()
    return s in ("true", "1", "yes")


def load_kodis_from_parquet(parquet_path: str) -> List[KODISNegotiation]:
    """Load KODIS negotiations from the processed parquet."""
    df = pd.read_parquet(parquet_path)
    return _df_to_negotiations(df)


def _df_to_negotiations(df: pd.DataFrame) -> List[KODISNegotiation]:
    """Convert DataFrame rows to KODISNegotiation objects."""
    negotiations = []

    for idx, row in df.iterrows():
        turns = parse_chat(str(row.get("formattedChat", "")))

        b_svi = {c: _safe_float(row.get(f"b_{c}")) for c in SVI_COLS}
        s_svi = {c: _safe_float(row.get(f"s_{c}")) for c in SVI_COLS}
        b_dfh = {c: _safe_float(row.get(f"b_{c}")) for c in DFH_COLS}
        s_dfh = {c: _safe_float(row.get(f"s_{c}")) for c in DFH_COLS}

        neg = KODISNegotiation(
            negotiation_id=str(row.get("negotiation_id", idx)),
            turns=turns,
            buyer_is_ai=_safe_bool(row.get("buyer_is_AI", False)),
            seller_is_ai=_safe_bool(row.get("seller_is_AI", False)),
            b_svi=b_svi,
            s_svi=s_svi,
            b_dfh=b_dfh,
            s_dfh=s_dfh,
            split=str(row.get("split", "")),
        )
        negotiations.append(neg)

    logger.info(f"Loaded {len(negotiations)} negotiations")
    return negotiations


@dataclass
class KODISDecisionPoint:
    """Evaluation point at a turn boundary in a KODIS negotiation."""
    negotiation_id: str
    turn_idx: int
    speaker: str                # Speaker of this turn
    history_text: str           # Cumulative text up to and including this turn
    recent_texts: List[str]     # Last 3 turns (for TF-IDF confounds)
    # Active speaker's SVI/DFH traits
    traits: Dict[str, float] = field(default_factory=dict)
    # Confound metadata
    total_turns: int = 0
    word_count: int = 0
    conversation_age_s: float = 0.0
    buyer_is_ai: bool = False
    seller_is_ai: bool = False


def _build_history(turns: List[KODISTurn], up_to: int) -> str:
    """Build cumulative history text up to turn index `up_to` (inclusive)."""
    parts = []
    for t in turns[:up_to + 1]:
        parts.append(f"{t.speaker}: {t.text}")
    return "\n".join(parts)


def extract_decision_points(
    negotiations: List[KODISNegotiation],
    min_turn: int = 2,
) -> List[KODISDecisionPoint]:
    """Extract evaluation decision points from KODIS negotiations.

    One decision point per turn i >= min_turn - 1, with history through
    turn i, so the first point sees min_turn turns. The speaking
    participant's SVI/DFH traits are attached.

    Args:
        negotiations: List of KODISNegotiation objects.
        min_turn: Number of turns in the first point's history;
            negotiations with fewer turns are skipped.
    """
    points = []

    for neg in negotiations:
        if len(neg.turns) < min_turn:
            continue

        first_ts = 0.0
        for t in neg.turns:
            if t.timestamp > 0:
                first_ts = t.timestamp
                break

        for i in range(min_turn - 1, len(neg.turns)):
            turn = neg.turns[i]
            history = _build_history(neg.turns, i)

            start = max(0, i - 2)
            recent = [neg.turns[j].text for j in range(start, i + 1)]

            age_s = 0.0
            if turn.timestamp > 0 and first_ts > 0:
                age_s = max(turn.timestamp - first_ts, 0.0)

            wc = sum(len(t.text.split()) for t in neg.turns[:i + 1])

            traits = neg.get_traits_for_speaker(turn.speaker)

            points.append(KODISDecisionPoint(
                negotiation_id=neg.negotiation_id,
                turn_idx=i,
                speaker=turn.speaker,
                history_text=history,
                recent_texts=recent,
                traits=traits,
                total_turns=len(neg.turns),
                word_count=wc,
                conversation_age_s=age_s,
                buyer_is_ai=neg.buyer_is_ai,
                seller_is_ai=neg.seller_is_ai,
            ))

    logger.info(
        f"Extracted {len(points)} decision points from "
        f"{len(negotiations)} negotiations (min_turn={min_turn})"
    )
    return points


def build_confound_features(
    points: List[KODISDecisionPoint],
    tfidf: Optional[TfidfVectorizer] = None,
    fit_tfidf: bool = True,
    max_tfidf_features: int = 500,
) -> Tuple[np.ndarray, TfidfVectorizer]:
    """Build confound feature matrix for decision points.

    Features (per decision point):
      - TF-IDF of recent context (last 3 turns)
      - turn_idx (raw)
      - log1p(word_count)
      - log1p(conversation_age_minutes)
      - log1p(total_turns)
      - buyer_is_ai (0/1)
      - seller_is_ai (0/1)

    No scaling is applied here; the evaluation models standardize all
    columns.

    Returns:
        (X_confound, fitted_tfidf): Feature matrix and the fitted vectorizer.
    """
    recent_texts = [" ".join(p.recent_texts) for p in points]

    if tfidf is None:
        tfidf = TfidfVectorizer(
            max_features=max_tfidf_features,
            stop_words="english",
            ngram_range=(1, 2),
        )
    if fit_tfidf:
        tfidf_matrix = tfidf.fit_transform(recent_texts).toarray()
    else:
        tfidf_matrix = tfidf.transform(recent_texts).toarray()

    scalars = np.zeros((len(points), 6))
    for i, p in enumerate(points):
        scalars[i, 0] = p.turn_idx
        scalars[i, 1] = np.log1p(p.word_count)
        scalars[i, 2] = np.log1p(p.conversation_age_s / 60.0)
        scalars[i, 3] = np.log1p(p.total_turns)
        scalars[i, 4] = float(p.buyer_is_ai)
        scalars[i, 5] = float(p.seller_is_ai)

    X = np.hstack([tfidf_matrix, scalars])
    logger.info(
        f"Confound features: {X.shape} "
        f"(TF-IDF {tfidf_matrix.shape[1]} + 6 scalar)"
    )
    return X, tfidf


def _extract_trait_arrays(
    points: List[KODISDecisionPoint],
) -> Dict[str, np.ndarray]:
    """Extract trait value arrays from decision points.

    Returns: {trait_name: (N,) float array with NaN where missing}
    """
    traits = {}
    for col in SVI_COLS + DFH_COLS:
        values = np.array([p.traits.get(col, float("nan")) for p in points])
        traits[col] = values
    return traits


def evaluate_all_methods(
    points_train: List[KODISDecisionPoint],
    points_test: List[KODISDecisionPoint],
    X_confound_train: np.ndarray,
    X_confound_test: np.ndarray,
    feature_sets_train: Dict[str, np.ndarray],
    feature_sets_test: Dict[str, np.ndarray],
    n_bootstrap: int = 1000,
    human_only_traits: bool = True,
) -> Dict[str, Dict[str, ContinuousEvalResult]]:
    """Score trait recovery for all methods.

    1. Add a random_null control: Gaussian features of width target_dim,
       the smallest width among the given feature sets.
    2. PCA-align every feature set to target_dim.
    3. For each SVI/DFH trait, compute ΔR² (human-human negotiations only
       when human_only_traits is True).

    The confound-only model is fit once per trait and reused for every
    method. Traits with fewer than 20 valid test points are skipped.

    Returns {method: {trait: result}}.
    """
    results: Dict[str, Dict[str, ContinuousEvalResult]] = {}

    cids_test = np.array([p.negotiation_id for p in points_test])
    traits_train = _extract_trait_arrays(points_train)
    traits_test = _extract_trait_arrays(points_test)

    # Work on copies to avoid mutating caller's dicts
    fs_train = dict(feature_sets_train)
    fs_test = dict(feature_sets_test)

    dims = [X.shape[1] for X in fs_train.values()]
    target_dim = min(dims) if dims else 64
    rng = np.random.default_rng(9999)
    fs_train["random_null"] = rng.normal(0, 1, (len(points_train), target_dim))
    fs_test["random_null"] = rng.normal(0, 1, (len(points_test), target_dim))

    logger.info(f"Aligning all feature sets to {target_dim} dimensions:")
    aligned_train, aligned_test = align_feature_dims(
        fs_train, fs_test, target_dim=target_dim,
    )

    logger.info("\n=== Trait Recovery (SVI/DFH) ===")

    # Optionally filter to Human-Human only (both surveys completed)
    if human_only_traits:
        hh_mask_train = np.array([
            not p.buyer_is_ai and not p.seller_is_ai for p in points_train
        ])
        hh_mask_test = np.array([
            not p.buyer_is_ai and not p.seller_is_ai for p in points_test
        ])
    else:
        hh_mask_train = np.ones(len(points_train), dtype=bool)
        hh_mask_test = np.ones(len(points_test), dtype=bool)

    for trait_name in SVI_COLS + DFH_COLS:
        yt_train = traits_train[trait_name]
        yt_test = traits_test[trait_name]

        mask_train = hh_mask_train & ~np.isnan(yt_train)
        mask_test = hh_mask_test & ~np.isnan(yt_test)

        if mask_test.sum() < 20:
            logger.warning(f"Skipping trait {trait_name}: only {mask_test.sum()} valid test samples")
            continue

        lid_dim = SVI_TO_LID_MAPPING.get(trait_name, "?")
        logger.info(
            f"\n  Trait: {trait_name} (LID-Bench ~ {lid_dim}) "
            f"(train={mask_train.sum()}, test={mask_test.sum()})"
        )

        confound_pred_trait, _, _ = _fit_continuous_confound(
            X_confound_train[mask_train], yt_train[mask_train],
            X_confound_test[mask_test],
        )

        for name in aligned_train:
            if name not in results:
                results[name] = {}
            results[name][trait_name] = evaluate_continuous_method(
                method_name=name,
                target_name=trait_name,
                y_train=yt_train[mask_train],
                y_test=yt_test[mask_test],
                X_confound_train=X_confound_train[mask_train],
                X_confound_test=X_confound_test[mask_test],
                X_method_train=aligned_train[name][mask_train],
                X_method_test=aligned_test[name][mask_test],
                cluster_ids_test=cids_test[mask_test],
                n_bootstrap=n_bootstrap,
                confound_pred_test=confound_pred_trait,
            )

    return results
