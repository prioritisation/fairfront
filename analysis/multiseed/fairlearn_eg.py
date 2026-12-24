"""In-processing baseline: fairlearn ExponentiatedGradient (reductions approach, Agarwal et al. 2018)
around the same forest, on the same splits and the same forest randomness. Added after the
pre-submission review; not in the analysis plan, so every result here is exploratory.

The base learner is the forest of reweigh.py: bootstrap samples and per-tree seeds are drawn exactly as
RandomForestTransparent.fit draws them, and each tree is fitted with the row weights that the
reductions method passes to the learner. The sensitive attribute is used only in training.
Constraints: the five of the paper's measures that fairlearn supports (precision and NPV difference
have no fairlearn constraint). Two predictions are reported: the randomised classifier that the
method returns (eg_rand) and a deterministic version that predicts positive when its probability
of a positive is at least 0.5 (eg_det).

Usage: python fairlearn_eg.py TREES_NPZ OUT_CSV_GZ SETTING SEED [--tuned TUNED_CSV] [--sims N] [--sim I]
       [--measures m1,m2] [--max-iter 50] [--eps 0.01]
The repository root (src/, data/) is RF_ROOT if set, else two folders above this file.
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from fairlearn.reductions import (ExponentiatedGradient, ErrorRateParity, DemographicParity,
                                  TruePositiveRateParity, EqualizedOdds, FalsePositiveRateParity)

ROOT = Path(os.environ.get("RF_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
from src.datasets import load_dataset                 # noqa: E402
from src.forest import majority_vote                  # noqa: E402
from src.metrics import evaluate as evaluate_metrics, FAIRNESS_METRICS  # noqa: E402

FLAGS = {"none": (None, 1), "leaf5": (None, 5), "leaf25": (None, 25), "leaf100": (None, 100),
         "depth3": (3, 1), "depth5": (5, 1), "depth10": (10, 1), "depth5_leaf5": (5, 5)}
CONSTRAINTS = {"accuracy_difference": ErrorRateParity, "statistical_parity": DemographicParity,
               "equal_opportunity": TruePositiveRateParity, "equalized_odds": EqualizedOdds,
               "fpr_difference": FalsePositiveRateParity}
COLS = ["accuracy", "balanced_accuracy"] + list(FAIRNESS_METRICS)


class SameForest:
    """The forest of reweigh.py as a learner that accepts row weights. Labels are 0/1 here."""

    def __init__(self, sim_seed, n_trees, max_depth, min_leaf, n_feat_sub):
        self.sim_seed, self.n_trees = sim_seed, n_trees
        self.max_depth, self.min_leaf, self.n_feat_sub = max_depth, min_leaf, n_feat_sub

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in ("sim_seed", "n_trees", "max_depth", "min_leaf", "n_feat_sub")}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X), np.asarray(y).astype(int)
        n = len(y)
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        rng = np.random.default_rng(self.sim_seed)
        self.trees_ = []
        for _ in range(self.n_trees):
            boot, tseed = rng.choice(n, size=n, replace=True), int(rng.integers(0, 2**31 - 1))
            t = DecisionTreeClassifier(max_depth=self.max_depth, random_state=tseed,
                                       max_features=self.n_feat_sub, min_samples_leaf=self.min_leaf)
            wb = w[boot]
            if wb.sum() <= 0:          # all weight on rows outside this bootstrap sample
                wb = np.ones_like(wb)
            t.fit(X[boot], y[boot], sample_weight=wb)
            self.trees_.append(t)
        return self

    def predict(self, X):
        P = np.column_stack([np.where(t.predict(X) == 1, 1, -1) for t in self.trees_]).astype(np.int8)
        return (majority_vote(P) == 1).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trees"); ap.add_argument("out"); ap.add_argument("setting"); ap.add_argument("seed")
    ap.add_argument("--tuned", default=None, help="tuned.csv: only the splits whose tuned setting is this file's setting")
    ap.add_argument("--sims", type=int, default=None, help="only the first N of those splits")
    ap.add_argument("--sim", type=int, default=None, help="only this split")
    ap.add_argument("--measures", default=",".join(CONSTRAINTS))
    ap.add_argument("--max-iter", type=int, default=50)
    ap.add_argument("--eps", type=float, default=0.01)
    a = ap.parse_args()
    # Optional list of seeds left to another machine (one per line); such jobs exit without output.
    skip = ROOT / "fairlearn_skip_seeds.txt"
    if skip.exists() and a.seed in skip.read_text().split():
        return
    max_depth, min_leaf = FLAGS[a.setting]
    measures = a.measures.split(",")

    z = np.load(a.trees)
    dsname = Path(a.trees).name[len("results_"):].rsplit("_", 1)[0]
    ds = load_dataset(dsname, str(ROOT / "data"))
    X = ds.X.values if hasattr(ds.X, "values") else np.asarray(ds.X)
    y = np.asarray(ds.y.values if hasattr(ds.y, "values") else ds.y)
    s = np.asarray(ds.sensitive)
    T = z["tree_scores"].shape[1]
    n_feat_sub = max(1, int(np.sqrt(X.shape[1])))
    sims = list(range(z["idx_train"].shape[0]))
    if a.tuned:
        tu = pd.read_csv(a.tuned)
        sims = sorted(tu[(tu.dataset == dsname) & (tu.seed == int(a.seed)) & (tu.setting == a.setting)].sim)
    if a.sims is not None:
        sims = sims[:a.sims]
    if a.sim is not None:
        sims = [m for m in sims if m == a.sim]

    rows = []
    for sim in sims:
        sim_seed = int(z["sim_seeds"][sim])
        itr, ite = z["idx_train"][sim], z["idx_test"][sim]
        Xtr, ytr01, str_ = X[itr], (y[itr] == 1).astype(int), s[itr]
        Xte, yte, ste = X[ite], y[ite], s[ite]
        for m in measures:
            t0 = time.time()
            eg = ExponentiatedGradient(SameForest(sim_seed, T, max_depth, min_leaf, n_feat_sub),
                                       constraints=CONSTRAINTS[m](), eps=a.eps, max_iter=a.max_iter)
            eg.fit(Xtr, ytr01, sensitive_features=str_)
            fit_s = time.time() - t0
            p_rand = eg.predict(Xte, random_state=sim_seed)
            p_det = (eg._pmf_predict(Xte)[:, 1] >= 0.5).astype(int)
            n_used = int((eg.weights_ > 0).sum())
            for method, p in (("eg_rand", p_rand), ("eg_det", p_det)):
                e = evaluate_metrics(yte, np.where(p == 1, 1, -1), ste)
                rows.append({"setting": a.setting, "seed": a.seed, "dataset": dsname, "sim": sim,
                             "method": method, "target": m, "n_iter": len(eg.predictors_),
                             "n_forests_used": n_used, "fit_seconds": round(fit_s, 1),
                             **{c: e[c] for c in COLS}})
            print(f"{dsname} {a.setting} seed {a.seed} sim {sim} {m}: {fit_s:.0f}s, "
                  f"{len(eg.predictors_)} forests fitted, {n_used} used", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
