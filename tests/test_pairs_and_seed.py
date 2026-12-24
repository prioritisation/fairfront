"""All (performance, fairness) pairs get their own fronts, and runs reproduce.

Run with `python -m pytest tests` or directly: `python tests/test_pairs_and_seed.py`.
"""
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ensemble import evaluate_predictions  # noqa: E402
from src.metrics import FAIRNESS_METRICS, PERFORMANCE_METRICS  # noqa: E402


def _synthetic(seed=0, n_train=400, n_test=200, n_trees=30):
    """Imbalanced labels, trees of varied quality, so metrics disagree."""
    rng = np.random.default_rng(seed)

    def block(n):
        y = np.where(rng.random(n) < 0.15, 1, -1)
        s = (rng.random(n) < 0.4).astype(float)
        preds = np.empty((n, n_trees), dtype=int)
        for t in range(n_trees):
            flip = rng.uniform(0.05, 0.3)
            bias = rng.uniform(-0.3, 0.3)
            p = np.where(rng.random(n) < flip, -y, y)
            p = np.where((s == 1) & (rng.random(n) < abs(bias)), np.sign(bias) or 1, p)
            preds[:, t] = p
        return y, s, preds

    return block(n_train), block(n_test)


def test_every_pair_is_evaluated_and_selection_depends_on_both_objectives():
    (ytr, s_tr, ptr), (yte, s_te, pte) = _synthetic()
    perfs = list(PERFORMANCE_METRICS)
    fairs = list(FAIRNESS_METRICS)
    summary = evaluate_predictions(
        ptr, pte, ytr, yte, s_tr, s_te,
        fairness_metrics=fairs, performance_metrics=perfs,
        n_fronts_list=[1, 2, 3], percentages=[0.1, 0.5],
    )
    assert len(summary.ensemble_results) == len(perfs) * len(fairs) * 5
    assert summary.per_tree_scores.shape == (30, len(perfs) + len(fairs))

    seen = {(r.performance_metric, r.fairness_metric) for r in summary.ensemble_results}
    assert seen == {(p, f) for p in perfs for f in fairs}

    # get_result must address the pair, not just the fairness metric.
    a = summary.get_result("statistical_parity", 1, performance_metric="accuracy")
    b = summary.get_result("statistical_parity", 1, performance_metric="recall")
    assert a.performance_metric == "accuracy" and b.performance_metric == "recall"

    # On imbalanced data, changing ONLY the performance objective must change
    # the selected trees for at least some fairness metric.
    differs = any(
        summary.get_result(f, 1, performance_metric="accuracy").n_trees_selected
        != summary.get_result(f, 1, performance_metric="recall").n_trees_selected
        or summary.get_result(f, 1, performance_metric="accuracy").fairness_scores
        != summary.get_result(f, 1, performance_metric="recall").fairness_scores
        for f in fairs
    )
    assert differs


def test_per_tree_scores_columns_match_the_named_metrics():
    (ytr, s_tr, ptr), (yte, s_te, pte) = _synthetic(seed=3)
    perfs, fairs = ["f1", "accuracy"], ["equal_opportunity"]
    summary = evaluate_predictions(
        ptr, pte, ytr, yte, s_tr, s_te,
        fairness_metrics=fairs, performance_metrics=perfs, n_fronts_list=[1],
    )
    pcol, fcol = summary.score_columns("accuracy", "equal_opportunity")
    assert (pcol, fcol) == (1, 2)
    t = 5
    assert summary.per_tree_scores[t, pcol] == PERFORMANCE_METRICS["accuracy"](ytr, ptr[:, t])
    assert summary.per_tree_scores[t, fcol] == FAIRNESS_METRICS["equal_opportunity"](ytr, ptr[:, t], s_tr)


def _run(seed, n_jobs, out):
    from src.experiment import Experiment, ExperimentConfig

    cfg = ExperimentConfig(
        dataset="compas", n_trees_list=[20], n_simulations=2, n_jobs=n_jobs, seed=seed,
        performance_metrics=["accuracy", "f1"], fairness_metrics=["statistical_parity"],
        results_dir=out, logs_dir=out,
    )
    Experiment(cfg).run()
    # Release the log file so the temp directory can be deleted on Windows.
    for h in list(logging.getLogger().handlers):
        h.close()
        logging.getLogger().removeHandler(h)
    f = sorted(Path(out).glob("results_compas_*.json"))[-1]
    data = json.loads(f.read_text())
    return data, {
        (r["n_trees"], r["selection"], r["n_fronts"], r["percentage"],
         r["performance_metric"], r["fairness_metric"]): (
            r["mean_ensemble_fairness"], r["mean_ensemble_performance"], r["mean_rf_fairness"])
        for r in data["results"]
    }


def test_seeded_runs_reproduce_across_reruns_and_parallelism():
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2, \
            tempfile.TemporaryDirectory() as d3, tempfile.TemporaryDirectory() as d4:
        meta, a = _run(123, 1, d1)
        _, b = _run(123, -1, d2)
        _, c = _run(123, 1, d3)
        _, other = _run(124, 1, d4)
    assert a == b == c
    assert a != other
    assert meta["config"]["seed"] == 123
    assert {"python", "numpy", "scikit_learn", "cpu"} <= set(meta["environment"])
    assert {r["performance_metric"] for r in meta["results"]} == {"accuracy", "f1"}


if __name__ == "__main__":
    test_every_pair_is_evaluated_and_selection_depends_on_both_objectives()
    test_per_tree_scores_columns_match_the_named_metrics()
    test_seeded_runs_reproduce_across_reruns_and_parallelism()
    print("pair and seed tests passed")
