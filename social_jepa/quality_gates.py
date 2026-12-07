"""Quality gates for LID-Bench.

Each gate returns a GateResult; run_all_gates() produces a full qa_report.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score

from social_jepa.utils import (
    DYNAMIC_NAMES,
    NUM_ACTIONS,
    NUM_DYNAMIC,
    NUM_TRAITS,
    LIDConfig,
)
from social_jepa.dynamics import step
from social_jepa.data import RenderedEpisode
from social_jepa.policy import (
    TOTAL_CELLS,
    cell_index,
    compute_latent_bin,
    compute_time_gap_bin,
)

logger = logging.getLogger("social_jepa.quality_gates")


@dataclass
class GateResult:
    name: str
    passed: bool
    measured: float
    threshold: float
    direction: str  # "ge" (>=) or "le" (<=) or "eq"
    details: str = ""


@dataclass
class QAReport:
    gates: List[GateResult] = field(default_factory=list)
    all_passed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        def _convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_convert(v) for v in obj]
            return obj

        return _convert({
            "all_passed": self.all_passed,
            "gates": [asdict(g) for g in self.gates],
        })

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# G1: dynamics validity

def check_dynamics_validity(
    episodes: List[RenderedEpisode],
    cfg: LIDConfig,
    epsilon: float = 1e-4,
) -> GateResult:
    """Recompute Z_{t+1} from stored (Z_t, A_t, dt, noise) and verify.

    Only checks ID episodes (no OOD mechanism) because OOD episodes use
    modified transition functions or configs that don't match the base cfg.
    """
    max_err = 0.0
    checked = 0
    for ep in episodes:
        if ep.ood_mechanism is not None:
            continue
        traj = ep.trajectory
        ec = traj.episode_config
        T = len(traj.actions)
        for t in range(T):
            dynamic = traj.Z[t, NUM_TRAITS:].copy()
            traits = traj.Z[t, :NUM_TRAITS]
            a = int(traj.actions[t])
            dt = traj.time_gaps[t]
            noise = traj.noise[t]
            recomputed, _ = step(dynamic, traits, a, dt, ec, cfg, noise=noise)
            stored = traj.Z[t + 1, NUM_TRAITS:]
            err = np.max(np.abs(recomputed - stored))
            max_err = max(max_err, err)
            checked += 1

    return GateResult(
        name="dynamics_validity",
        passed=max_err <= epsilon,
        measured=max_err,
        threshold=epsilon,
        direction="le",
        details=f"Max recurrence error: {max_err:.2e} ({checked} transitions checked)",
    )


# Gate thresholds (G2 and G4 as in the paper's "Quality gates for LID-Bench" table)
R_MAX_SHORTCUT = 0.20         # G2 shortcut R^2 cap (TF-IDF -> OOD)
DELTA_LEXICAL = 0.70          # G4 lexical Jaccard cap (char n-gram)
R_MIN_SIGNAL_PROBE = 0.20     # post-hoc signal probe lower bound


# Diagnostic: signal probe (post-hoc, not blocking)

def check_signal_gate(
    train_texts: List[str],
    train_Z: np.ndarray,
    val_texts: List[str],
    val_Z: np.ndarray,
    r_min: float = R_MIN_SIGNAL_PROBE,
) -> GateResult:
    """Post-hoc signal-recoverability probe (not blocking).

    Probes whether interaction dynamics leave recoverable traces in
    rendered text with a Ridge probe on TF-IDF features. Not part of
    run_all_gates(). The paper's signal probe (frozen RoBERTa-base +
    Ridge) is scripts/supervised_control.py.
    """
    vectorizer = TfidfVectorizer(max_features=10000)
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)

    Y_train = train_Z[:, NUM_TRAITS:]  # dynamic coords only
    Y_val = val_Z[:, NUM_TRAITS:]

    # Sweep alpha and report the best; alpha=1 overfits at the
    # feature/sample ratios in LID-Bench.
    best_mean_r2 = -999.0
    best_alpha = 100.0
    best_per_coord: list = []
    for alpha in [1.0, 10.0, 100.0]:
        probe = Ridge(alpha=alpha)
        probe.fit(X_train, Y_train)
        preds = probe.predict(X_val)

        r2s = [r2_score(Y_val[:, j], preds[:, j]) for j in range(NUM_DYNAMIC)]
        mean = float(np.mean(r2s))
        if mean > best_mean_r2:
            best_mean_r2 = mean
            best_alpha = alpha
            best_per_coord = r2s

    details_parts = [f"{DYNAMIC_NAMES[j]}: {best_per_coord[j]:.4f}" for j in range(NUM_DYNAMIC)]
    details_parts.append(f"best_alpha={best_alpha}")

    return GateResult(
        name="signal_proxy_tfidf",
        passed=best_mean_r2 >= r_min,
        measured=best_mean_r2,
        threshold=r_min,
        direction="ge",
        details="Per-coord R^2: " + ", ".join(details_parts),
    )


# G2: shortcut gate (TF-IDF probe on OOD)

def check_shortcut_gate(
    train_texts: List[str],
    train_Z: np.ndarray,
    ood_texts: List[str],
    ood_Z: np.ndarray,
    r_max: float = R_MAX_SHORTCUT,
) -> GateResult:
    """G2 Shortcut gate: TF-IDF probe trained on ID, evaluated on OOD.

    Gate passes if mean R^2 across the six dynamic coordinates is
    <= r_max (default ``R_MAX_SHORTCUT``, the paper's threshold).
    """
    vectorizer = TfidfVectorizer(max_features=10000)
    X_train = vectorizer.fit_transform(train_texts)
    X_ood = vectorizer.transform(ood_texts)

    Y_train = train_Z[:, NUM_TRAITS:]
    Y_ood = ood_Z[:, NUM_TRAITS:]

    # Report the maximum R² over alphas, the most generous estimate of the
    # shortcut. Alpha=1 overfits at small N and gives negative R², which
    # would make the gate pass too easily.
    best_mean_r2 = -999.0
    best_alpha = 100.0
    best_per_coord: list = []
    for alpha in [1.0, 10.0, 100.0]:
        probe = Ridge(alpha=alpha)
        probe.fit(X_train, Y_train)
        preds = probe.predict(X_ood)

        r2s = [r2_score(Y_ood[:, j], preds[:, j]) for j in range(NUM_DYNAMIC)]
        mean = float(np.mean(r2s))
        if mean > best_mean_r2:
            best_mean_r2 = mean
            best_alpha = alpha
            best_per_coord = r2s

    details_parts = [f"{DYNAMIC_NAMES[j]}: {best_per_coord[j]:.4f}" for j in range(NUM_DYNAMIC)]
    details_parts.append(f"best_alpha={best_alpha}")

    return GateResult(
        name="shortcut_gate",
        passed=best_mean_r2 <= r_max,
        measured=best_mean_r2,
        threshold=r_max,
        direction="le",
        details="Per-coord R^2: " + ", ".join(details_parts),
    )


# G3: template isolation

def check_template_isolation(
    episodes: List[RenderedEpisode],
) -> GateResult:
    """Verify zero template-family overlap between train and eval splits."""
    train_families: set[int] = set()
    eval_families: set[int] = set()

    for ep in episodes:
        if "train" in ep.split_id.lower():
            train_families.add(ep.template_family)
        else:
            eval_families.add(ep.template_family)

    overlap = train_families & eval_families
    return GateResult(
        name="template_isolation",
        passed=len(overlap) == 0,
        measured=float(len(overlap)),
        threshold=0.0,
        direction="eq",
        details=f"Train families: {sorted(train_families)}, Eval families: {sorted(eval_families)}, Overlap: {sorted(overlap)}",
    )


# G4: lexical overlap cap

def _character_ngrams(text: str, ns: tuple[int, ...] = (3, 4, 5)) -> set[str]:
    """Extract character n-grams for the given n values."""
    text = text.lower()
    grams: set[str] = set()
    for n in ns:
        for i in range(len(text) - n + 1):
            grams.add(text[i : i + n])
    return grams


def check_lexical_overlap(
    train_texts: List[str],
    eval_texts: List[str],
    delta: float = DELTA_LEXICAL,
    ns: tuple[int, ...] = (3, 4, 5),
) -> GateResult:
    """G4 Lexical overlap cap: character n-gram Jaccard between ID-train and eval.

    Gate passes if the Jaccard similarity of the n-gram sets is <= delta
    (default ``DELTA_LEXICAL``, the paper's threshold). The cap targets
    gross duplication (leaked templates, shared boilerplate) while
    permitting normal linguistic overlap.
    """
    train_grams: set[str] = set()
    for text in train_texts:
        train_grams |= _character_ngrams(text, ns)

    eval_grams: set[str] = set()
    for text in eval_texts:
        eval_grams |= _character_ngrams(text, ns)

    if not train_grams and not eval_grams:
        return GateResult(
            name="lexical_overlap",
            passed=True,
            measured=0.0,
            threshold=delta,
            direction="le",
            details="No text in either split",
        )

    intersection = len(train_grams & eval_grams)
    union = len(train_grams | eval_grams)
    jaccard = intersection / union if union > 0 else 0.0

    return GateResult(
        name="lexical_overlap",
        passed=jaccard <= delta,
        measured=jaccard,
        threshold=delta,
        direction="le",
        details=(
            f"Train n-grams: {len(train_grams)}, "
            f"Eval n-grams: {len(eval_grams)}, "
            f"Intersection: {intersection}, Jaccard: {jaccard:.4f}"
        ),
    )


# G5: action leakage

def check_action_leakage(
    texts: List[str],
    actions: np.ndarray,
    threshold: float = 0.34,
) -> GateResult:
    """Action leakage gate: predict A_t from user text Y_{t+1} on OOD.

    TF-IDF + LogisticRegression, trained on the first 70% of samples in
    input order and tested on the rest. Gate passes if accuracy <=
    threshold (chance is 1 / NUM_ACTIONS = 0.125).
    """
    if len(texts) < 20:
        return GateResult(
            name="action_leakage",
            passed=True,
            measured=1.0 / NUM_ACTIONS,
            threshold=threshold,
            direction="le",
            details="Too few OOD samples to evaluate; defaulting to chance",
        )

    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(texts)
    y = actions.astype(int)

    n = len(texts)
    split = max(1, int(n * 0.7))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if len(np.unique(y_train)) < 2 or len(y_test) == 0:
        return GateResult(
            name="action_leakage",
            passed=True,
            measured=1.0 / NUM_ACTIONS,
            threshold=threshold,
            direction="le",
            details="Insufficient class diversity; defaulting to chance",
        )

    clf = LogisticRegression(max_iter=500, random_state=42, solver="lbfgs")
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = float(accuracy_score(y_test, preds))

    return GateResult(
        name="action_leakage",
        passed=acc <= threshold,
        measured=acc,
        threshold=threshold,
        direction="le",
        details=f"Accuracy: {acc:.4f} (chance={1.0/NUM_ACTIONS:.4f})",
    )


# G6: coverage

def check_coverage(
    episodes: List[RenderedEpisode],
    cfg: LIDConfig,
    n_min: int = 1,
    min_expected_for_support: float = 3.0,
) -> GateResult:
    """Coverage gate: verify minimum support per in-support (action, latent_bin, tg_bin) cell.

    Counts transitions from train-split episodes only. ``n_min`` is
    enforced only for cells designated as in-support. Cells
    whose expected count under the empirical marginals is below
    ``min_expected_for_support`` are structurally rare and excluded from
    the strict check.
    """
    counts = np.zeros(TOTAL_CELLS, dtype=np.int64)

    for ep in episodes:
        if "train" not in ep.split_id.lower():
            continue
        traj = ep.trajectory
        for t in range(len(traj.actions)):
            dynamic = traj.Z[t, NUM_TRAITS:]
            action = int(traj.actions[t])
            dt = float(traj.time_gaps[t])
            lb = compute_latent_bin(dynamic, cfg)
            tb = compute_time_gap_bin(dt, cfg)
            idx = cell_index(action, lb, tb)
            counts[idx] += 1

    total = int(counts.sum())
    if total == 0:
        return GateResult(
            name="coverage",
            passed=False,
            measured=0.0,
            threshold=float(n_min),
            direction="ge",
            details="No train transitions found",
        )

    in_support_mask = np.ones(TOTAL_CELLS, dtype=bool)
    action_marginals = np.zeros(NUM_ACTIONS)
    latent_marginals = np.zeros(12)
    tg_marginals = np.zeros(3)
    for idx in range(TOTAL_CELLS):
        a = idx // (12 * 3)
        rem = idx % (12 * 3)
        lb = rem // 3
        tb = rem % 3
        action_marginals[a] += counts[idx]
        latent_marginals[lb] += counts[idx]
        tg_marginals[tb] += counts[idx]
    action_marginals /= max(total, 1)
    latent_marginals /= max(total, 1)
    tg_marginals /= max(total, 1)

    for idx in range(TOTAL_CELLS):
        a = idx // (12 * 3)
        rem = idx % (12 * 3)
        lb = rem // 3
        tb = rem % 3
        exp_count = total * action_marginals[a] * latent_marginals[lb] * tg_marginals[tb]
        if exp_count < min_expected_for_support:
            in_support_mask[idx] = False

    n_in_support = int(in_support_mask.sum())
    in_support_counts = counts[in_support_mask]
    support_min = int(in_support_counts.min()) if n_in_support > 0 else 0
    support_filled = int((in_support_counts >= n_min).sum()) if n_in_support > 0 else 0

    filled_total = int((counts >= n_min).sum())
    not_in_support = TOTAL_CELLS - n_in_support

    passed = support_min >= n_min if n_in_support > 0 else False

    return GateResult(
        name="coverage",
        passed=passed,
        measured=float(support_min),
        threshold=float(n_min),
        direction="ge",
        details=(
            f"In-support cells: {n_in_support}/{TOTAL_CELLS} "
            f"(excluded {not_in_support} structurally rare), "
            f"Min count (in-support): {support_min}, "
            f"Filled (in-support): {support_filled}/{n_in_support}, "
            f"Filled (all): {filled_total}/{TOTAL_CELLS}"
        ),
    )


# Running all gates

def _split_episodes(
    episodes: List[RenderedEpisode],
) -> tuple[List[RenderedEpisode], List[RenderedEpisode], List[RenderedEpisode]]:
    """Split episodes into train, val/test (ID non-train), and OOD."""
    train, id_eval, ood = [], [], []
    for ep in episodes:
        sid = ep.split_id.lower()
        if "train" in sid:
            train.append(ep)
        elif ep.ood_mechanism is not None:
            ood.append(ep)
        else:
            id_eval.append(ep)
    return train, id_eval, ood


def _extract_texts_and_Z(
    episodes: List[RenderedEpisode],
) -> tuple[List[str], np.ndarray]:
    """Extract flat lists of user_response texts and corresponding Z_{t+1}."""
    texts = []
    Z_list = []
    for ep in episodes:
        traj = ep.trajectory
        for t, text in enumerate(ep.user_responses):
            texts.append(text)
            Z_list.append(traj.Z[t + 1])
    return texts, np.array(Z_list)


def _extract_texts_and_actions(
    episodes: List[RenderedEpisode],
) -> tuple[List[str], np.ndarray]:
    """Extract flat lists of user_response texts and corresponding actions."""
    texts = []
    actions_list = []
    for ep in episodes:
        traj = ep.trajectory
        for t, text in enumerate(ep.user_responses):
            texts.append(text)
            actions_list.append(int(traj.actions[t]))
    return texts, np.array(actions_list)


def run_all_gates(
    episodes: List[RenderedEpisode],
    cfg: LIDConfig,
    r_max: float = R_MAX_SHORTCUT,
    epsilon_dyn: float = 1e-4,
    n_min_coverage: int = 1,
    delta_lexical: float = DELTA_LEXICAL,
    action_leakage_threshold: float = 0.34,
) -> QAReport:
    """Run the six blocking quality gates and return a QA report.

    Matches G1-G6 of the paper's "Quality gates for LID-Bench" table:
        G1 dynamics validity, G2 shortcut R^2, G3 template isolation,
        G4 lexical overlap, G5 action leakage, G6 coverage.

    G2 and G5 are skipped when there are no OOD episodes, G2 and G4 when
    there are no train episodes, and G4 when there are no eval (ID or OOD)
    episodes; a skipped gate is absent from the report.

    The post-hoc signal probe (check_signal_gate) is a diagnostic, not
    blocking, and is not included; call it directly if needed.
    """
    report = QAReport()

    train_eps, id_eval_eps, ood_eps = _split_episodes(episodes)

    # G1: dynamics validity (ID transitions only; OOD skipped)
    report.gates.append(check_dynamics_validity(episodes, cfg, epsilon_dyn))
    logger.info(f"G1 dynamics validity: {'PASS' if report.gates[-1].passed else 'FAIL'}")

    if train_eps and ood_eps:
        train_texts, train_Z = _extract_texts_and_Z(train_eps)
        ood_texts, ood_Z = _extract_texts_and_Z(ood_eps)
        report.gates.append(
            check_shortcut_gate(train_texts, train_Z, ood_texts, ood_Z, r_max)
        )
        logger.info(f"G2 shortcut gate: {'PASS' if report.gates[-1].passed else 'FAIL'} (R^2={report.gates[-1].measured:.4f})")

    report.gates.append(check_template_isolation(episodes))
    logger.info(f"G3 template isolation: {'PASS' if report.gates[-1].passed else 'FAIL'}")

    if train_eps and (id_eval_eps or ood_eps):
        train_texts, _ = _extract_texts_and_Z(train_eps)
        eval_all = id_eval_eps + ood_eps
        eval_texts, _ = _extract_texts_and_Z(eval_all)
        report.gates.append(
            check_lexical_overlap(train_texts, eval_texts, delta=delta_lexical)
        )
        logger.info(f"G4 lexical overlap: {'PASS' if report.gates[-1].passed else 'FAIL'} (Jaccard={report.gates[-1].measured:.4f})")

    if ood_eps:
        ood_texts_leak, ood_actions = _extract_texts_and_actions(ood_eps)
        report.gates.append(
            check_action_leakage(ood_texts_leak, ood_actions, threshold=action_leakage_threshold)
        )
        logger.info(f"G5 action leakage: {'PASS' if report.gates[-1].passed else 'FAIL'} (acc={report.gates[-1].measured:.4f})")

    report.gates.append(check_coverage(episodes, cfg, n_min_coverage))
    logger.info(f"G6 coverage: {'PASS' if report.gates[-1].passed else 'FAIL'}")

    report.all_passed = all(g.passed for g in report.gates)
    return report
