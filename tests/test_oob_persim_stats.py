"""Out-of-bag scoring, per-simulation storage and the paired statistics.

Run with `python -m pytest tests` or directly: `python tests/test_oob_persim_stats.py`.
"""
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.model_selection import train_test_split  # noqa: E402

from src import persim, stats  # noqa: E402
from src.datasets import load_dataset  # noqa: E402
from src.ensemble import compute_per_tree_scores  # noqa: E402
from src.forest import RandomForestTransparent  # noqa: E402

DATA = Path(__file__).parent.parent / "data"


def test_holm_and_benjamini_hochberg_match_hand_computed_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(stats.holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(stats.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
    assert (stats.holm(p) >= p).all() and (stats.benjamini_hochberg(p) >= p).all()
    assert stats.holm(np.array([0.9, 0.8])).max() <= 1.0


def test_paired_test_agrees_with_scipy_and_separates_effect_from_noise():
    from scipy import stats as sp
    rng = np.random.default_rng(0)
    forest = 0.20 + rng.normal(0, 0.02, 30)
    better = forest - 0.01 + rng.normal(0, 0.003, 30)       # ensemble clearly fairer
    same = forest + rng.normal(0, 0.003, 30)                # no effect
    a, b = stats.paired_test(forest, better), stats.paired_test(forest, same)
    assert a["mean_diff"] > 0 and a["p_t"] < 1e-6 and a["p_wilcoxon"] < 1e-3
    assert b["p_t"] > 0.05
    assert abs(a["p_t"] - sp.ttest_rel(forest, better).pvalue) < 1e-12
    assert 0.03 < a["relative_gain"] < 0.07                 # about 0.01 / 0.20


def _adult():
    ds = load_dataset("adult", str(DATA))
    X, y = ds.X.iloc[:4000], np.asarray(ds.y)[:4000]
    s = np.asarray(ds.sensitive)[:4000]
    return train_test_split(X, y, s, test_size=0.2, random_state=1, stratify=y)


def test_oob_mask_and_oob_scores_are_held_out():
    Xtr, Xte, ytr, yte, s_tr, s_te = _adult()
    rf = RandomForestTransparent(n_trees=30, random_state=3).fit(Xtr, ytr)
    mask = rf.oob_mask(len(ytr))
    assert mask.shape == (len(ytr), 30)
    assert abs(mask.mean() - 0.368) < 0.02                  # about 1/e of rows are out-of-bag
    for t in range(3):                                      # out-of-bag means not drawn by the tree
        assert not np.isin(np.flatnonzero(mask[:, t]), rf.bootstrap_indices_[t]).any()
    P_tr, P_te = rf.predict_all_trees(Xtr), rf.predict_all_trees(Xte)
    train_scores = compute_per_tree_scores(P_tr, ytr, s_tr, ["statistical_parity"], performance_metrics=["accuracy"])
    oob_scores = compute_per_tree_scores(P_tr, ytr, s_tr, ["statistical_parity"], performance_metrics=["accuracy"], oob_mask=mask)
    test_acc = (P_te == yte[:, None]).mean()
    # the training score flatters unregularised trees; the out-of-bag one tracks the test score
    assert abs(oob_scores[:, 0].mean() - test_acc) < abs(train_scores[:, 0].mean() - test_acc) - 0.03
    assert oob_scores.shape == train_scores.shape


def _run(selection_scores, n_jobs, out):
    from src.experiment import Experiment, ExperimentConfig
    cfg = ExperimentConfig(
        dataset="compas", n_trees_list=[20, 40], n_simulations=3, n_jobs=n_jobs, selection_scores=selection_scores,
        performance_metrics=["accuracy", "f1"], fairness_metrics=["statistical_parity"], results_dir=out, logs_dir=out)
    Experiment(cfg).run()
    for h in list(logging.getLogger().handlers):
        h.close()
        logging.getLogger().removeHandler(h)
    f = sorted(Path(out).glob("results_compas_*.json"))[-1]
    return f, json.loads(f.read_text())


def test_per_simulation_sidecar_matches_the_json_and_is_reproducible():
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2, tempfile.TemporaryDirectory() as d3:
        f1, j1 = _run("train", 1, d1)
        f2, _ = _run("train", -1, d2)
        f3, j3 = _run("oob", 1, d3)
        s1, s2, s3 = persim.load(f1), persim.load(f2), persim.load(f3)
        assert j1["config"]["selection_scores"] == "train" and j3["config"]["selection_scores"] == "oob"
        assert s1.keys() == s2.keys()
        for k in s1:                                         # same seed: identical across n_jobs
            for name in persim.FIELDS:
                assert np.array_equal(s1[k][name], s2[k][name]), (k, name)
        assert all(v["ens_fair"].shape == (3,) for v in s1.values())
        for r in j1["results"]:                              # sidecar rows are the JSON rows' simulations
            key = (r["n_trees"], r["selection"], r["n_fronts"] if r["selection"] == "fronts" else r["percentage"],
                   r["performance_metric"], r["fairness_metric"])
            assert abs(s1[key]["ens_fair"].mean() - r["mean_ensemble_fairness"]) < 1e-12
            assert abs(s1[key]["rf_fair"].mean() - r["mean_rf_fairness"]) < 1e-12
            assert abs(s1[key]["ens_perf"].mean() - r["mean_ensemble_performance"][key[3]]) < 1e-12
        # OOB scoring changes which trees are selected, not the standard forest
        assert any(not np.array_equal(s1[k]["ens_fair"], s3[k]["ens_fair"]) for k in s1)
        assert all(np.array_equal(s1[k]["rf_fair"], s3[k]["rf_fair"]) for k in s1)


if __name__ == "__main__":
    test_holm_and_benjamini_hochberg_match_hand_computed_values()
    test_paired_test_agrees_with_scipy_and_separates_effect_from_noise()
    test_oob_mask_and_oob_scores_are_held_out()
    test_per_simulation_sidecar_matches_the_json_and_is_reproducible()
    print("oob, per-simulation and statistics tests passed")
