"""Evaluation utilities shared across methods.

Provides:
- T2 metrics: effect sign accuracy, rank correlation, and sign accuracy
  by boundary stratum.
- Collapse diagnostics: per-dimension variance, off-diagonal covariance,
  singular-value spectra.

The T1 metrics are computed in ``scripts/eval_multistep.py`` and
``scripts/run_baselines.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


# T2: counterfactual action effects

@dataclass
class T2Result:
    sign_accuracy: float = 0.0
    rank_correlation: float = 0.0
    boundary_stratified_sign: Dict[str, float] = field(default_factory=dict)


def evaluate_t2(
    predicted_effects: np.ndarray,
    oracle_effects: np.ndarray,
    boundary_distances: Optional[np.ndarray] = None,
) -> T2Result:
    """Compute T2 metrics.

    Parameters
    ----------
    predicted_effects : (N, A, D) predicted Δz per action per coord.
    oracle_effects : (N, A, D) oracle expected Δz per action per coord.
    boundary_distances : (N,) |u'Z_t − b| for boundary stratification.
    """
    result = T2Result()

    pred_signs = np.sign(predicted_effects)
    oracle_signs = np.sign(oracle_effects)
    result.sign_accuracy = float(np.mean(pred_signs == oracle_signs))

    # Rank correlation: per evaluation point, rank actions by predicted
    # improvement on a scalarized objective and compare to oracle ranking.
    # Same weights as reward_weights in configs/defaults.yaml.
    from scipy.stats import spearmanr
    reward_weights = np.array([1.0, -0.8, -0.2, -0.3, -0.5, -0.6])
    pred_scores = (predicted_effects * reward_weights[None, None, :]).sum(axis=-1)
    oracle_scores = (oracle_effects * reward_weights[None, None, :]).sum(axis=-1)

    corrs = []
    for i in range(pred_scores.shape[0]):
        rho, _ = spearmanr(pred_scores[i], oracle_scores[i])
        if not np.isnan(rho):
            corrs.append(rho)
    result.rank_correlation = float(np.mean(corrs)) if corrs else 0.0

    if boundary_distances is not None:
        near = boundary_distances < 0.5
        moderate = (boundary_distances >= 0.5) & (boundary_distances < 1.5)
        far = boundary_distances >= 1.5
        for label, mask in [("near", near), ("moderate", moderate), ("far", far)]:
            if mask.sum() > 0:
                ps = pred_signs[mask]
                os = oracle_signs[mask]
                result.boundary_stratified_sign[label] = float(np.mean(ps == os))

    return result


@dataclass
class CollapseDiagnostics:
    per_dim_variance: np.ndarray = field(default_factory=lambda: np.array([]))
    off_diag_cov_energy: float = 0.0
    singular_values: np.ndarray = field(default_factory=lambda: np.array([]))
    effective_rank: float = 0.0


def compute_collapse_diagnostics(embeddings: np.ndarray) -> CollapseDiagnostics:
    """Compute collapse diagnostic statistics for a set of embeddings.

    Parameters
    ----------
    embeddings : (N, d_s) encoder embeddings.
    """
    diag = CollapseDiagnostics()

    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    diag.per_dim_variance = np.var(centered, axis=0)

    N, d = centered.shape
    cov = (centered.T @ centered) / max(N - 1, 1)
    off_diag = cov ** 2
    np.fill_diagonal(off_diag, 0.0)
    diag.off_diag_cov_energy = float(off_diag.sum() / d)

    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    diag.singular_values = s

    # Effective rank: exp(entropy of normalized singular values)
    s_norm = s / (s.sum() + 1e-12)
    s_norm = s_norm[s_norm > 1e-12]
    entropy = -float(np.sum(s_norm * np.log(s_norm)))
    diag.effective_rank = float(np.exp(entropy))

    return diag
