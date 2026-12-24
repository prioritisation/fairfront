"""min_samples_leaf: default is the standard forest, larger values stop memorising.

Run with `python -m pytest tests` or directly: `python tests/test_regularisation.py`.
"""
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.model_selection import train_test_split  # noqa: E402

from src.datasets import load_dataset  # noqa: E402
from src.forest import RandomForestTransparent  # noqa: E402

DATA = Path(__file__).parent.parent / "data"


def _split():
    ds = load_dataset("adult", str(DATA))
    X, y = ds.X.iloc[:4000], np.asarray(ds.y)[:4000]
    return train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)


def test_default_leaf_size_is_the_standard_forest():
    Xtr, Xte, ytr, yte = _split()
    a = RandomForestTransparent(n_trees=10, random_state=3).fit(Xtr, ytr)
    b = RandomForestTransparent(n_trees=10, random_state=3, min_samples_leaf=1).fit(Xtr, ytr)
    assert (a.predict_all_trees(Xte) == b.predict_all_trees(Xte)).all()
    assert (a.predict_all_trees(Xtr) == b.predict_all_trees(Xtr)).all()


def test_larger_leaves_stop_memorising_and_shrink_the_train_test_gap():
    Xtr, Xte, ytr, yte = _split()
    gaps = {}
    for leaf in (1, 25):
        rf = RandomForestTransparent(n_trees=20, random_state=3, min_samples_leaf=leaf).fit(Xtr, ytr)
        tr = (rf.predict_all_trees(Xtr) == ytr[:, None]).mean()
        te = (rf.predict_all_trees(Xte) == yte[:, None]).mean()
        gaps[leaf] = tr - te
    assert gaps[25] < gaps[1] - 0.03, gaps


def test_experiment_records_the_forest_settings():
    from src.experiment import Experiment, ExperimentConfig

    with tempfile.TemporaryDirectory() as d:
        cfg = ExperimentConfig(
            dataset="compas", n_trees_list=[20], n_simulations=1, n_jobs=1, min_samples_leaf=25,
            performance_metrics=["accuracy"], fairness_metrics=["statistical_parity"],
            results_dir=d, logs_dir=d,
        )
        Experiment(cfg).run()
        for h in list(logging.getLogger().handlers):
            h.close()
            logging.getLogger().removeHandler(h)
        data = json.loads(sorted(Path(d).glob("results_compas_*.json"))[-1].read_text())
    assert data["config"]["min_samples_leaf"] == 25 and data["config"]["max_depth"] is None


if __name__ == "__main__":
    test_default_leaf_size_is_the_standard_forest()
    test_larger_leaves_stop_memorising_and_shrink_the_train_test_gap()
    test_experiment_records_the_forest_settings()
    print("regularisation tests passed")
