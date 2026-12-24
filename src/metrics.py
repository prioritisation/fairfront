"""
Fairness metrics computed as absolute differences between two sensitive groups.

All metric functions share the signature:
    fn(y_true, y_pred, sensitive) -> float

The `sensitive` array is binary (0 / 1).  All metrics are non-negative; lower
values indicate better fairness.

The module-level FAIRNESS_METRICS dict acts as a registry so callers can look
up metrics by name without importing individual functions. PERFORMANCE_METRICS
is the analogous registry for plain (non-fairness) classifier performance.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _group_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    group: int,
) -> tuple[int, int, int, int]:
    mask = sensitive == group
    if mask.sum() == 0:
        raise ValueError(f"No samples found for sensitive group {group!r}")

    # Counted directly rather than via sklearn's confusion_matrix. The labels
    # are always -1/+1 here, so the four cells are four boolean reductions;
    # sklearn's version spends the overwhelming majority of its time in
    # generic input validation (type_of_target/check_array/unique), which
    # dominated the whole pipeline when called this often. Samples whose true
    # or predicted label is neither -1 nor +1 fall into none of the four
    # counts, matching what confusion_matrix(..., labels=[-1, 1]) did.
    yt = y_true[mask]
    yp = y_pred[mask]
    true_pos_label = yt == 1
    true_neg_label = yt == -1
    pred_pos_label = yp == 1
    pred_neg_label = yp == -1

    tn = int(np.count_nonzero(true_neg_label & pred_neg_label))
    fp = int(np.count_nonzero(true_neg_label & pred_pos_label))
    fn = int(np.count_nonzero(true_pos_label & pred_neg_label))
    tp = int(np.count_nonzero(true_pos_label & pred_pos_label))
    return tn, fp, fn, tp


def _group_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    group: int,
) -> dict[str, float]:
    tn, fp, fn, tp = _group_confusion_matrix(y_true, y_pred, sensitive, group)
    total = tp + tn + fp + fn
    return {
        "accuracy":      (tp + tn) / total,
        "tpr":           tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "fpr":           fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        "precision":     tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "positive_rate": (tp + fp) / total,
    }


# ---------------------------------------------------------------------------
# Public metric functions
# ---------------------------------------------------------------------------

def accuracy_difference(
    y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray
) -> float:
    g0 = _group_rates(y_true, y_pred, sensitive, 0)
    g1 = _group_rates(y_true, y_pred, sensitive, 1)
    return abs(g1["accuracy"] - g0["accuracy"])


def statistical_parity_difference(
    y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray
) -> float:
    g0 = _group_rates(y_true, y_pred, sensitive, 0)
    g1 = _group_rates(y_true, y_pred, sensitive, 1)
    return abs(g1["positive_rate"] - g0["positive_rate"])


def equal_opportunity_difference(
    y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray
) -> float:
    g0 = _group_rates(y_true, y_pred, sensitive, 0)
    g1 = _group_rates(y_true, y_pred, sensitive, 1)
    return abs(g1["tpr"] - g0["tpr"])


def equalized_odds_difference(
    y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray
) -> float:
    g0 = _group_rates(y_true, y_pred, sensitive, 0)
    g1 = _group_rates(y_true, y_pred, sensitive, 1)
    return max(abs(g1["tpr"] - g0["tpr"]), abs(g1["fpr"] - g0["fpr"]))


def fpr_difference(
    y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray
) -> float:
    g0 = _group_rates(y_true, y_pred, sensitive, 0)
    g1 = _group_rates(y_true, y_pred, sensitive, 1)
    return abs(g1["fpr"] - g0["fpr"])


def precision_difference(
    y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray
) -> float:
    g0 = _group_rates(y_true, y_pred, sensitive, 0)
    g1 = _group_rates(y_true, y_pred, sensitive, 1)
    return abs(g1["precision"] - g0["precision"])


def recall_difference(
    y_true: np.ndarray, y_pred: np.ndarray, sensitive: np.ndarray
) -> float:
    """Negative predictive value (NPV) difference: |NPV_1 - NPV_0|.
    NPV = TN / (TN + FN) — how often the model is correct when it predicts negative.
    Distinct from precision_difference (PPV) and from equal_opportunity (TPR).
    """
    tn0, fp0, fn0, tp0 = _group_confusion_matrix(y_true, y_pred, sensitive, 0)
    tn1, fp1, fn1, tp1 = _group_confusion_matrix(y_true, y_pred, sensitive, 1)
    npv0 = tn0 / (tn0 + fn0) if (tn0 + fn0) > 0 else 0.0
    npv1 = tn1 / (tn1 + fn1) if (tn1 + fn1) > 0 else 0.0
    return abs(npv1 - npv0)


# ---------------------------------------------------------------------------
# Registry — fairness (group-difference) metrics
# ---------------------------------------------------------------------------

FAIRNESS_METRICS: dict[str, Callable] = {
    "accuracy_difference":        accuracy_difference,
    "statistical_parity":         statistical_parity_difference,
    "equal_opportunity":          equal_opportunity_difference,
    "equalized_odds":             equalized_odds_difference,
    "fpr_difference":             fpr_difference,
    "precision_difference":       precision_difference,
    "recall_difference":          recall_difference,
}

METRIC_LABELS: dict[str, str] = {
    "accuracy_difference":        "Accuracy Difference",
    "statistical_parity":         "Positive Classification Difference",
    "equal_opportunity":          "TPR Difference",
    "equalized_odds":             "Equalized Odds",
    "fpr_difference":             "FPR Difference",
    "precision_difference":       "Precision Difference",
    "recall_difference":          "NPV Difference",
}


# ---------------------------------------------------------------------------
# Registry — plain performance metrics
# ---------------------------------------------------------------------------

# Plain performance metrics are computed from one confusion matrix rather than
# through sklearn's scorers: the labels are always -1/+1, and sklearn's
# per-call input validation was the dominant cost when every tree and every
# selection is scored on every metric. Definitions match sklearn's
# (pos_label=1, zero_division=0, balanced accuracy = mean recall over the
# classes present in y_true); tests/test_metrics_fast.py checks them against
# sklearn directly.

def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """(tn, fp, fn, tp) for -1/+1 labels; other labels fall in no cell."""
    yt_pos, yt_neg = y_true == 1, y_true == -1
    yp_pos, yp_neg = y_pred == 1, y_pred == -1
    return (
        int(np.count_nonzero(yt_neg & yp_neg)),
        int(np.count_nonzero(yt_neg & yp_pos)),
        int(np.count_nonzero(yt_pos & yp_neg)),
        int(np.count_nonzero(yt_pos & yp_pos)),
    )


def _accuracy_c(tn, fp, fn, tp) -> float:
    return (tp + tn) / (tn + fp + fn + tp)

def _balanced_accuracy_c(tn, fp, fn, tp) -> float:
    recalls = []
    if tp + fn > 0:
        recalls.append(tp / (tp + fn))
    if tn + fp > 0:
        recalls.append(tn / (tn + fp))
    return float(np.mean(recalls)) if recalls else float("nan")

def _f1_c(tn, fp, fn, tp) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else 0.0

def _precision_c(tn, fp, fn, tp) -> float:
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0

def _recall_c(tn, fp, fn, tp) -> float:
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


# name -> function of the four confusion counts
_PERFORMANCE_FROM_COUNTS: dict[str, Callable] = {
    "accuracy":          _accuracy_c,
    "balanced_accuracy": _balanced_accuracy_c,
    "f1":                _f1_c,
    "precision":         _precision_c,
    "recall":            _recall_c,
}

PERFORMANCE_METRICS: dict[str, Callable] = {
    name: (lambda y, p, _f=fn: float(_f(*_counts(y, p))))
    for name, fn in _PERFORMANCE_FROM_COUNTS.items()
}

PERFORMANCE_LABELS: dict[str, str] = {
    "accuracy":          "Accuracy",
    "balanced_accuracy": "Balanced Accuracy",
    "f1":                "F1 Score",
    "precision":         "Precision",
    "recall":            "Recall",
}


def _fairness_from_counts(c0: tuple, c1: tuple) -> dict[str, float]:
    """Every FAIRNESS_METRICS value from the two groups' (tn, fp, fn, tp)."""
    def rates(c):
        tn, fp, fn, tp = c
        total = tp + tn + fp + fn
        return {
            "accuracy":      (tp + tn) / total,
            "tpr":           tp / (tp + fn) if (tp + fn) > 0 else 0.0,
            "fpr":           fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            "precision":     tp / (tp + fp) if (tp + fp) > 0 else 0.0,
            "positive_rate": (tp + fp) / total,
            "npv":           tn / (tn + fn) if (tn + fn) > 0 else 0.0,
        }
    g0, g1 = rates(c0), rates(c1)
    tpr_d = abs(g1["tpr"] - g0["tpr"])
    fpr_d = abs(g1["fpr"] - g0["fpr"])
    return {
        "accuracy_difference":  abs(g1["accuracy"] - g0["accuracy"]),
        "statistical_parity":   abs(g1["positive_rate"] - g0["positive_rate"]),
        "equal_opportunity":    tpr_d,
        "equalized_odds":       max(tpr_d, fpr_d),
        "fpr_difference":       fpr_d,
        "precision_difference": abs(g1["precision"] - g0["precision"]),
        "recall_difference":    abs(g1["npv"] - g0["npv"]),
    }


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> dict[str, float]:
    """Return all performance metrics plus all fairness metrics as a flat dict.

    Computed from one overall and two per-group confusion matrices. The
    individual functions in the two registries stay the reference
    definitions (and are what per-tree scoring calls).
    """
    groups = []
    for g in (0, 1):
        mask = sensitive == g
        if not mask.any():
            raise ValueError(f"No samples found for sensitive group {g!r}")
        groups.append(_counts(y_true[mask], y_pred[mask]))
    counts = _counts(y_true, y_pred)
    results = {name: float(fn(*counts)) for name, fn in _PERFORMANCE_FROM_COUNTS.items()}
    results.update(_fairness_from_counts(*groups))
    return results
