"""Evaluation utilities for the KODIS transfer experiments.

Provides encoding, dimensionality alignment, and evaluation functions
that work with any dataset exposing decision points with a
`.history_text` attribute.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from social_jepa.dataset import truncate_history

logger = logging.getLogger("social_jepa.real_data_eval")


def tokenize_batch(
    points: list,
    tokenizer,
    max_len: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize + truncate + pad a batch of decision points.

    Points must have a `.history_text` attribute (duck-typed). Histories
    longer than 512 tokens keep their first 128 and last 384 tokens, as in
    Social-JEPA training.
    Returns (input_ids, attention_mask), both of shape (N, L) with
    L = min(longest truncated history in the batch, max_len), right-padded.
    """
    batch_ids = []
    actual_max = 0
    for p in points:
        ids = tokenizer.encode(p.history_text, add_special_tokens=True)
        ids = truncate_history(ids, k_init=128, k_recent=384)
        batch_ids.append(ids)
        actual_max = max(actual_max, len(ids))
    actual_max = min(actual_max, max_len)

    N = len(points)
    input_ids = torch.full((N, actual_max), tokenizer.pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros(N, actual_max, dtype=torch.long)
    for i, ids in enumerate(batch_ids):
        L = min(len(ids), actual_max)
        input_ids[i, :L] = torch.tensor(ids[:L], dtype=torch.long)
        attn_mask[i, :L] = 1
    return input_ids, attn_mask


def encode_decision_points(
    model,
    points: list,
    tokenizer,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode with Social-JEPA encoder (backbone + learned projection -> d_s).

    Returns (N, d_s).
    """
    dev = torch.device(device)
    model.eval()
    all_emb = []

    for start in range(0, len(points), batch_size):
        bp = points[start:start + batch_size]
        ids, mask = tokenize_batch(bp, tokenizer)
        with torch.no_grad():
            emb = model.encoder(ids.to(dev), mask.to(dev), corrupt=False)
            all_emb.append(emb.cpu().numpy())

    embeddings = np.concatenate(all_emb, axis=0)
    logger.info(f"Social-JEPA encoder: {embeddings.shape}")
    return embeddings


def encode_backbone_only(
    model,
    points: list,
    tokenizer,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode with Social-JEPA's backbone only (mean-pooled, no projection).

    Uses ``model.encoder.backbone`` as loaded from the checkpoint: pretrained
    RoBERTa-base if that run froze the encoder, fine-tuned otherwise.
    Returns (N, hidden_size), 768 for RoBERTa-base.
    """
    dev = torch.device(device)
    model.eval()
    all_emb = []

    for start in range(0, len(points), batch_size):
        bp = points[start:start + batch_size]
        ids, mask = tokenize_batch(bp, tokenizer)
        with torch.no_grad():
            out = model.encoder.backbone(
                input_ids=ids.to(dev), attention_mask=mask.to(dev),
            )
            hidden = out.last_hidden_state  # (B, L, 768)
            mask_f = mask.to(dev).unsqueeze(-1).float()
            pooled = (hidden * mask_f).sum(1) / mask_f.sum(1).clamp(min=1.0)
            all_emb.append(pooled.cpu().numpy())

    embeddings = np.concatenate(all_emb, axis=0)
    logger.info(f"RoBERTa backbone (no projection): {embeddings.shape}")
    return embeddings


def encode_with_simcse(
    points: list,
    tokenizer_name: str = "princeton-nlp/sup-simcse-roberta-large",
    device: str = "cpu",
    batch_size: int = 16,
) -> np.ndarray:
    """Encode with SimCSE-RoBERTa-Large (355M, frozen, generic encoder).

    CLS-pooled. Each history is cut to its first 4096 characters and then
    its first 512 tokens, so long histories lose their end (tokenize_batch
    keeps the start and the end). ``tokenizer_name`` also names the model.
    Returns (N, 1024).
    """
    from transformers import AutoTokenizer, AutoModel

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    mdl = AutoModel.from_pretrained(tokenizer_name).to(device).eval()
    dev = torch.device(device)
    all_emb = []

    for start in range(0, len(points), batch_size):
        bp = points[start:start + batch_size]
        texts = [p.history_text[:4096] for p in bp]
        encoded = tok(
            texts, padding=True, truncation=True, max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = mdl(**{k: v.to(dev) for k, v in encoded.items()})
            # CLS pooling (SimCSE convention)
            emb = out.last_hidden_state[:, 0]
            all_emb.append(emb.cpu().numpy())

    embeddings = np.concatenate(all_emb, axis=0)
    logger.info(f"SimCSE-RoBERTa-Large: {embeddings.shape}")
    return embeddings


def align_feature_dims(
    features_train: Dict[str, np.ndarray],
    features_test: Dict[str, np.ndarray],
    target_dim: int = 64,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """PCA-reduce every feature set wider than target_dim to target_dim.

    Narrower sets pass through unchanged. Callers set target_dim to the
    smallest width among the sets they compare (Social-JEPA's d_s in
    eval_kodis.py), so every set ends at the same width.

    PCA is fit on train, applied frozen to test.
    """
    aligned_train = {}
    aligned_test = {}

    for name, X_train in features_train.items():
        X_test = features_test[name]
        d = X_train.shape[1]

        if d <= target_dim:
            aligned_train[name] = X_train
            aligned_test[name] = X_test
        else:
            pca = PCA(n_components=target_dim, random_state=42)
            aligned_train[name] = pca.fit_transform(X_train)
            aligned_test[name] = pca.transform(X_test)
            var_explained = pca.explained_variance_ratio_.sum()
            logger.info(
                f"  PCA {name}: {d} -> {target_dim} "
                f"({var_explained:.1%} variance retained)"
            )

    return aligned_train, aligned_test


def cluster_bootstrap_indices(
    cluster_ids: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample with replacement at the cluster level, return sample indices.

    Decision points from the same negotiation are correlated, so whole
    clusters are resampled.
    """
    unique_clusters = np.unique(cluster_ids)
    sampled = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
    indices = []
    for cid in sampled:
        indices.extend(np.where(cluster_ids == cid)[0].tolist())
    return np.array(indices)


@dataclass
class ContinuousEvalResult:
    """Results from continuous incremental value evaluation for one method."""
    method_name: str = ""
    target_name: str = ""
    r2_confound: float = 0.0
    r2_combined: float = 0.0
    delta_r2: float = 0.0
    n_samples: int = 0
    feature_dim: int = 0
    bootstrap_ci_r2: Tuple[float, float] = (0.0, 0.0)


def _fit_continuous_confound(
    X_confound_train: np.ndarray,
    y_train: np.ndarray,
    X_confound_test: np.ndarray,
) -> Tuple[np.ndarray, "StandardScaler", "RidgeCV"]:
    """Fit confound-only regression once, return test predictions.

    Returns (pred_test, scaler, model).
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_confound_train)
    X_te = scaler.transform(X_confound_test)
    reg = RidgeCV(alphas=np.logspace(-3, 5, 20), cv=5)
    reg.fit(X_tr, y_train)
    pred = reg.predict(X_te)
    return pred, scaler, reg


def evaluate_continuous_method(
    method_name: str,
    target_name: str,
    y_train: np.ndarray,
    y_test: np.ndarray,
    X_confound_train: np.ndarray,
    X_confound_test: np.ndarray,
    X_method_train: np.ndarray,
    X_method_test: np.ndarray,
    cluster_ids_test: np.ndarray,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 2026,
    confound_pred_test: Optional[np.ndarray] = None,
) -> ContinuousEvalResult:
    """Test whether a method's features add incremental predictive value (continuous).

    Compares Ridge regression (with CV-tuned alpha):
      Model A: confound features only
      Model B: confound + method features

    If ``confound_pred_test`` is provided, the confound-only model is not
    refit, so callers evaluating several methods fit it once.
    """
    result = ContinuousEvalResult(
        method_name=method_name,
        target_name=target_name,
    )
    result.n_samples = len(y_test)
    result.feature_dim = X_method_test.shape[1]

    if len(y_train) < 5 or len(y_test) < 5:
        return result

    if confound_pred_test is not None:
        pred_c = confound_pred_test
    else:
        pred_c, _, _ = _fit_continuous_confound(
            X_confound_train, y_train, X_confound_test,
        )

    # Combined model: always fit fresh (method features differ per call)
    X_comb_train = np.hstack([X_confound_train, X_method_train])
    X_comb_test = np.hstack([X_confound_test, X_method_test])

    scaler_j = StandardScaler()
    X_j_tr = scaler_j.fit_transform(X_comb_train)
    X_j_te = scaler_j.transform(X_comb_test)

    reg_j = RidgeCV(alphas=np.logspace(-3, 5, 20), cv=5)
    reg_j.fit(X_j_tr, y_train)
    pred_j = reg_j.predict(X_j_te)

    r2_c = float(r2_score(y_test, pred_c))
    r2_j = float(r2_score(y_test, pred_j))

    result.r2_confound = r2_c
    result.r2_combined = r2_j
    result.delta_r2 = r2_j - r2_c

    # Cluster bootstrap CIs: resample test predictions (models already fit)
    rng = np.random.default_rng(bootstrap_seed)
    boot_dr2 = []

    for _ in range(n_bootstrap):
        idx = cluster_bootstrap_indices(cluster_ids_test, rng)
        if len(idx) < 10:
            continue
        try:
            rc = float(r2_score(y_test[idx], pred_c[idx]))
            rj = float(r2_score(y_test[idx], pred_j[idx]))
            boot_dr2.append(rj - rc)
        except Exception:
            continue

    if boot_dr2:
        result.bootstrap_ci_r2 = (
            float(np.percentile(boot_dr2, 2.5)),
            float(np.percentile(boot_dr2, 97.5)),
        )

    logger.info(
        f"  {method_name} -> {target_name}: dR2 = {result.delta_r2:+.4f} "
        f"[{result.bootstrap_ci_r2[0]:+.4f}, {result.bootstrap_ci_r2[1]:+.4f}] "
        f"(confound={result.r2_confound:.4f}, combined={result.r2_combined:.4f})"
    )
    return result
