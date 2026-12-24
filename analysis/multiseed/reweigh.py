"""Reweighing baseline (Kamiran & Calders 2012) on the same splits and the same forest randomness.

For every simulation of one saved result file: refit the forest with each training row weighted by
w(s, y) = P(s) P(y) / P(s, y) (training-set frequencies). Bootstrap samples and per-tree seeds are drawn
exactly as RandomForestTransparent.fit draws them, so the only difference from the standard forest
is the weighting. --check refits with unit weights and verifies the saved tree predictions are reproduced.

Usage: python reweigh.py TREES_NPZ OUT_CSV_GZ SETTING SEED [--check] [--sims N]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]  # repository root (holds src/ and data/)
sys.path.insert(0, str(ROOT))
from src.datasets import load_dataset                 # noqa: E402
from src.forest import majority_vote                  # noqa: E402
from src.metrics import evaluate as evaluate_metrics, FAIRNESS_METRICS  # noqa: E402

FLAGS = {"none": (None, 1), "leaf5": (None, 5), "leaf25": (None, 25), "leaf100": (None, 100),
         "depth3": (3, 1), "depth5": (5, 1), "depth10": (10, 1), "depth5_leaf5": (5, 5)}
COLS = ["accuracy", "balanced_accuracy"] + list(FAIRNESS_METRICS)

ap = argparse.ArgumentParser()
ap.add_argument("trees"); ap.add_argument("out"); ap.add_argument("setting"); ap.add_argument("seed")
ap.add_argument("--check", action="store_true"); ap.add_argument("--sims", type=int, default=None)
ap.add_argument("--tuned", default=None, help="tuned.csv: refit only the splits whose tuned setting is this file's setting")
a = ap.parse_args()
max_depth, min_leaf = FLAGS[a.setting]

t0 = time.time()
z = np.load(a.trees)
dsname = Path(a.trees).name[len("results_"):].rsplit("_", 1)[0]
ds = load_dataset(dsname, str(ROOT / "data"))
X = ds.X.values if hasattr(ds.X, "values") else np.asarray(ds.X)
y = np.asarray(ds.y.values if hasattr(ds.y, "values") else ds.y)
s = np.asarray(ds.sensitive)
n_train, n_test = int(z["n_train"]), int(z["n_test"])
T = z["tree_scores"].shape[1]
n_feat_sub = max(1, int(np.sqrt(X.shape[1])))   # max_features="sqrt", as in RandomForestTransparent
n_sims = z["idx_train"].shape[0] if a.sims is None else a.sims

sims = range(n_sims)
if a.tuned:
    tu = pd.read_csv(a.tuned)
    sims = sorted(tu[(tu.dataset == dsname) & (tu.seed == int(a.seed)) & (tu.setting == a.setting)].sim)
rows = []
for sim in sims:
    sim_seed = int(z["sim_seeds"][sim])
    itr, ite = z["idx_train"][sim], z["idx_test"][sim]
    Xtr, ytr, str_ = X[itr], y[itr], s[itr]
    Xte, yte, ste = X[ite], y[ite], s[ite]
    if a.check:
        w = np.ones(n_train)
    else:
        w = np.empty(n_train)
        for g in (0, 1):
            for c in (-1, 1):
                m = (str_ == g) & (ytr == c)
                assert m.any(), f"empty (s={g}, y={c}) cell in split {sim}"
                w[m] = (str_ == g).mean() * (ytr == c).mean() / m.mean()
    rng = np.random.default_rng(sim_seed)
    samples = [(rng.choice(n_train, size=n_train, replace=True), int(rng.integers(0, 2**31 - 1))) for _ in range(T)]
    P = np.empty((n_test, T), dtype=np.int8)
    for t, (boot, tseed) in enumerate(samples):
        tree = DecisionTreeClassifier(max_depth=max_depth, random_state=tseed, max_features=n_feat_sub,
                                      min_samples_leaf=min_leaf)
        tree.fit(Xtr[boot], ytr[boot], sample_weight=w[boot])
        P[:, t] = tree.predict(Xte)
    if a.check:
        saved = np.unpackbits(z["pred_test_bits"][sim], axis=-1, count=n_test).T
        same = np.mean((P == 1) == saved.astype(bool))
        print(f"sim {sim}: share of test predictions identical to the saved forest {same:.6f}")
        assert same == 1.0, f"refit does not reproduce the saved forest in split {sim}"
    e = evaluate_metrics(yte, majority_vote(P), ste)
    rows.append({"setting": a.setting, "seed": a.seed, "dataset": dsname, "sim": sim,
                 "method": "reweigh" if not a.check else "refit_check", **{c: e[c] for c in COLS}})

pd.DataFrame(rows).to_csv(a.out, index=False)
print(f"{a.trees}: sims {len(sims)}, {time.time() - t0:.0f}s")
