"""The confusion-count metrics must agree with sklearn and with the registry.

Run with `python -m pytest tests` or directly: `python tests/test_metrics_fast.py`.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.metrics import (  # noqa: E402
    accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
)

from src.metrics import FAIRNESS_METRICS, PERFORMANCE_METRICS, evaluate  # noqa: E402

_SKLEARN = {
    "accuracy":          lambda y, p: accuracy_score(y, p),
    "balanced_accuracy": lambda y, p: balanced_accuracy_score(y, p),
    "f1":                lambda y, p: f1_score(y, p, pos_label=1, zero_division=0),
    "precision":         lambda y, p: precision_score(y, p, pos_label=1, zero_division=0),
    "recall":            lambda y, p: recall_score(y, p, pos_label=1, zero_division=0),
}


def _close(a, b):
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-12


def _check(y, p, s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = evaluate(y, p, s)
        for k, ref in _SKLEARN.items():
            assert _close(PERFORMANCE_METRICS[k](y, p), ref(y, p)), ("registry", k)
            assert _close(got[k], ref(y, p)), ("evaluate", k)
    for k, fn in FAIRNESS_METRICS.items():
        assert _close(got[k], fn(y, p, s)), ("fairness", k)
    assert set(got) == set(_SKLEARN) | set(FAIRNESS_METRICS)


def test_matches_sklearn_and_registry_on_random_data():
    for seed in range(60):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(30, 400))
        y = np.where(rng.random(n) < rng.uniform(0.02, 0.98), 1, -1)
        p = np.where(rng.random(n) < rng.uniform(0.02, 0.98), 1, -1)
        s = (rng.random(n) < rng.uniform(0.1, 0.9)).astype(float)
        if s.min() == s.max():
            s[0] = 1 - s[0]
        _check(y, p, s)


def test_degenerate_predictions():
    y = np.array([1, 1, -1, -1, 1, -1, 1, -1])
    s = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    for p in (np.ones(8, int), -np.ones(8, int)):
        _check(y, p, s)


def test_single_class_truth():
    s = np.array([0, 0, 1, 1, 0, 1], dtype=float)
    for y in (np.ones(6, int), -np.ones(6, int)):
        _check(y, np.array([1, -1, 1, -1, 1, -1]), s)


if __name__ == "__main__":
    test_matches_sklearn_and_registry_on_random_data()
    test_degenerate_predictions()
    test_single_class_truth()
    print("metrics tests passed")
