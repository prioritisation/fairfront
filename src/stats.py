"""Paired tests for "is the ensemble fairer than the standard forest?".

Simulation i of the ensemble and simulation i of the standard forest come from
the same fitted forest, so the natural unit is the paired difference
d_i = forest violation - ensemble violation (positive = ensemble fairer).
Many cells are tested at once (datasets x measures x strategies), so p-values
are adjusted for multiplicity; the cells are not independent (they share
forests), which Benjamini-Hochberg tolerates under positive dependence.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_test(forest: np.ndarray, ensemble: np.ndarray) -> dict:
    """Paired comparison of per-simulation violations (lower is fairer).

    Returns the mean difference (positive = ensemble fairer), its standard
    error, the paired t-test p-value, the Wilcoxon signed-rank p-value, and the
    mean difference as a fraction of the forest's mean violation.
    """
    d = np.asarray(forest, dtype=float) - np.asarray(ensemble, dtype=float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    if n > 1 and sd > 0:
        p_t = float(stats.ttest_1samp(d, 0.0).pvalue)
    else:
        p_t = 1.0 if mean == 0 else 0.0
    nonzero = d[d != 0]
    if len(nonzero) >= 1:
        try:
            p_w = float(stats.wilcoxon(nonzero).pvalue)
        except ValueError:
            p_w = 1.0
    else:
        p_w = 1.0
    base = float(np.mean(forest))
    return {"n": n, "mean_diff": mean, "se": float(se), "p_t": p_t, "p_wilcoxon": p_w,
            "relative_gain": mean / base if base > 1e-12 else float("nan")}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values; controls the false discovery rate)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)[::-1]
    m = len(p)
    adj = np.empty(m)
    running = 1.0
    for rank, idx in enumerate(order):
        i = m - rank
        running = min(running, p[idx] * m / i)
        adj[idx] = min(1.0, running)
    return adj
