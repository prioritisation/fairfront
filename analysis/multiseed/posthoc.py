"""Post-hoc analyses from saved per-tree data (no forest is refitted).

For one result file (<result>.trees.npz + .persim.npz), every simulation:
  1. Re-run the paper's selection (src.ensemble.evaluate_predictions) on the saved
     predictions and scores; check it reproduces the stored ensemble fairness.
  2. Random-subset control: for every selected ensemble size k, R random subsets of
     k trees from the same forest, same majority vote, same test rows.
  3. Out-of-bag accuracy of the full forest (training rows only; bootstraps
     regenerated from the simulation seed exactly as RandomForestTransparent.fit draws them).
  4. Hardt et al. group thresholds (fairlearn ThresholdOptimizer) on the forest's
     vote share, fitted on training rows (in-sample vote share, and out-of-bag vote share).

Usage: python posthoc.py TREES_NPZ OUT_CSV_GZ SETTING SEED [--scores train|oob] [--no-hardt] [--draws R]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # repository root (holds src/ and data/)
sys.path.insert(0, str(ROOT))
from src.datasets import load_dataset            # noqa: E402
from src.ensemble import evaluate_predictions, compute_per_tree_scores  # noqa: E402
from src.forest import majority_vote             # noqa: E402
from src.metrics import evaluate as evaluate_metrics, FAIRNESS_METRICS  # noqa: E402

FAIR = list(FAIRNESS_METRICS)
HARDT = {"statistical_parity": "demographic_parity", "equal_opportunity": "true_positive_rate_parity",
         "equalized_odds": "equalized_odds", "fpr_difference": "false_positive_rate_parity"}
HARDT_DRAWS = 20
OBJ = {"accuracy": "accuracy_score", "balanced_accuracy": "balanced_accuracy_score"}

ap = argparse.ArgumentParser()
ap.add_argument("trees"); ap.add_argument("out"); ap.add_argument("setting"); ap.add_argument("seed")
ap.add_argument("--no-hardt", action="store_true")
ap.add_argument("--scores", choices=["train", "oob"], default="train", help="rows the trees were scored on in this grid"); ap.add_argument("--draws", type=int, default=100)
ap.add_argument("--sims", type=int, default=None, help="only the first N simulations (testing)")
a = ap.parse_args()

t_start = time.time()
z = np.load(a.trees)
persim = np.load(a.trees.replace(".trees.npz", ".persim.npz"))
pkeys = {tuple(json.loads(k)): i for i, k in enumerate(persim["keys"])}
dsname = Path(a.trees).name[len("results_"):].rsplit("_", 1)[0]
ds = load_dataset(dsname, str(ROOT / "data"))
y_all = np.asarray(ds.y.values if hasattr(ds.y, "values") else ds.y)
s_all = np.asarray(ds.sensitive)
cols = [str(c) for c in z["score_columns"]]
perf_cols = [c for c in cols if c not in FAIRNESS_METRICS]
fair_cols = [c for c in cols if c in FAIRNESS_METRICS]
n_train, n_test = int(z["n_train"]), int(z["n_test"])
n_sims = z["idx_train"].shape[0] if a.sims is None else a.sims

if not a.no_hardt:
    from sklearn.base import BaseEstimator, ClassifierMixin
    from fairlearn.postprocessing import ThresholdOptimizer

    class Score(BaseEstimator, ClassifierMixin):
        """Pre-fitted 'estimator' whose prediction is the stored vote share (column 0 of X)."""
        def fit(self, X, y):
            self.classes_ = np.array([0, 1]); self.fitted_ = True; return self
        def predict(self, X):
            return np.asarray(X)[:, 0]

rows, worst, score_gap = [], 0.0, 0.0
for sim in range(n_sims):
    sim_seed = int(z["sim_seeds"][sim])
    itr, ite = z["idx_train"][sim], z["idx_test"][sim]
    ytr, yte, str_, ste = y_all[itr], y_all[ite], s_all[itr], s_all[ite]
    btr = np.unpackbits(z["pred_train_bits"][sim], axis=-1, count=n_train).T.astype(bool)  # (rows, trees)
    bte = np.unpackbits(z["pred_test_bits"][sim], axis=-1, count=n_test).T.astype(bool)
    P_tr = np.where(btr, 1, -1).astype(np.int8); P_te = np.where(bte, 1, -1).astype(np.int8)
    T = P_tr.shape[1]
    base = dict(setting=a.setting, seed=a.seed, dataset=dsname, sim=sim)

    # 3. out-of-bag accuracy of the full forest (bootstraps as in RandomForestTransparent.fit)
    rng = np.random.default_rng(sim_seed)
    oob = np.ones((n_train, T), dtype=bool)
    for t in range(T):
        oob[rng.choice(n_train, size=n_train, replace=True), t] = False
        rng.integers(0, 2**31 - 1)
    n_oob = oob.sum(1)
    pos_oob = (btr & oob).sum(1)
    has = n_oob > 0
    share_oob = np.where(has, pos_oob / np.maximum(n_oob, 1), btr.mean(1))
    oob_vote = np.where(share_oob * 2 > 1, 1, np.where(share_oob * 2 < 1, -1, 1))
    ev_oob = evaluate_metrics(ytr, oob_vote, str_)

    # 1. the paper's selection, reproduced from the saved scores
    # Scores recomputed in float64 with the paper's own function: the saved copy is float32,
    # and rounding can reorder near-tied trees on the Pareto fronts.
    per_tree = compute_per_tree_scores(P_tr, ytr, str_, fair_cols, performance_metrics=perf_cols,
                                       oob_mask=oob if a.scores == "oob" else None)
    score_gap = max(score_gap, float(np.abs(per_tree - z["tree_scores"][sim]).max()))
    summ = evaluate_predictions(P_tr, P_te, ytr, yte, str_, ste, fairness_metrics=fair_cols,
                                n_fronts_list=[1, 2, 3], percentages=[0.1, 0.3, 0.5],
                                per_tree_scores=per_tree, performance_metrics=perf_cols)
    rf_te = evaluate_metrics(yte, majority_vote(P_te), ste)
    rows.append({**base, "method": "rf", **{m: rf_te[m] for m in ["accuracy", "balanced_accuracy"] + FAIR},
                 "train_accuracy": summ.rf_performance_train["accuracy"],
                 "oob_accuracy": ev_oob["accuracy"], "oob_balanced_accuracy": ev_oob["balanced_accuracy"],
                 "oob_rows_missing": int((~has).sum()),
                 "constant_trees": int(((btr.sum(0) == 0) | (btr.sum(0) == n_train)).sum())})

    # 2. random subsets, R per distinct size; votes on test rows, all metrics
    rand = {}
    for k in sorted({r.n_trees_selected for r in summ.ensemble_results}):
        rr = np.random.default_rng([sim_seed, k, 7])
        vals = []
        for _ in range(a.draws):
            sub = rr.permutation(T)[:k]
            e = evaluate_metrics(yte, majority_vote(P_te, sub), ste)
            vals.append([e[m] for m in ["accuracy", "balanced_accuracy"] + FAIR])
        rand[k] = pd.DataFrame(vals, columns=["accuracy", "balanced_accuracy"] + FAIR)

    for r in summ.ensemble_results:
        sel = "fronts" if r.n_fronts is not None else "percentage"
        lvl = r.n_fronts if r.n_fronts is not None else r.percentage
        key = (T, sel, lvl, r.performance_metric, r.fairness_metric)
        stored = persim["ens_fair"][pkeys[key], sim]
        worst = max(worst, abs(stored - r.fairness_scores[r.fairness_metric]))
        R = rand[r.n_trees_selected]; tgt = r.fairness_metric; k = r.n_trees_selected
        # Same-size controls (review point 1e): the k best trees by the performance score alone,
        # and the k best by the fairness score alone (stable sort, ties by tree index).
        pc, fc = perf_cols.index(r.performance_metric), len(perf_cols) + fair_cols.index(tgt)
        top_p = np.argsort(-per_tree[:, pc], kind="stable")[:k]
        top_f = np.argsort(per_tree[:, fc], kind="stable")[:k]
        e_p = evaluate_metrics(yte, majority_vote(P_te, top_p), ste)
        e_f = evaluate_metrics(yte, majority_vote(P_te, top_f), ste)
        rows.append({**base, "method": "pareto", "objective": r.performance_metric, "target": tgt,
                     "selection": sel, "level": lvl, "k": r.n_trees_selected,
                     **{m: r.performance[m] for m in ["accuracy", "balanced_accuracy"]},
                     **{m: r.fairness_scores[m] for m in FAIR},
                     "rand_target": R[tgt].mean(), "rand_accuracy": R["accuracy"].mean(),
                     "rand_balanced_accuracy": R["balanced_accuracy"].mean(),
                     "rand_share_worse": float((R[tgt] > r.fairness_scores[tgt]).mean()),
                     "rand_share_tied": float((R[tgt] == r.fairness_scores[tgt]).mean()),
                     "topperf_target": e_p[tgt], "topperf_accuracy": e_p["accuracy"],
                     "topperf_balanced_accuracy": e_p["balanced_accuracy"],
                     "topfair_target": e_f[tgt], "topfair_accuracy": e_f["accuracy"],
                     "topfair_balanced_accuracy": e_f["balanced_accuracy"]})

    # 4. Hardt et al. thresholds on the forest's vote share
    if not a.no_hardt:
        share_tr, share_te = btr.mean(1), bte.mean(1)
        y01 = (ytr == 1).astype(int)
        for fit_on, s_fit in (("train", share_tr), ("oob", share_oob)):
            for tgt, cons in HARDT.items():
                for obj, fobj in OBJ.items():
                    to = ThresholdOptimizer(estimator=Score().fit(None, None), constraints=cons, objective=fobj,
                                            prefit=True, predict_method="predict")
                    to.fit(s_fit.reshape(-1, 1), y01, sensitive_features=str_)
                    # predict() is randomised: average the metrics over HARDT_DRAWS draws.
                    ev = []
                    for d in range(HARDT_DRAWS):
                        p = to.predict(share_te.reshape(-1, 1), sensitive_features=ste, random_state=sim_seed * 100 + d)
                        e = evaluate_metrics(yte, np.where(p == 1, 1, -1), ste)
                        ev.append([e[m] for m in ["accuracy", "balanced_accuracy"] + FAIR])
                    ev = np.mean(ev, axis=0)
                    rows.append({**base, "method": f"hardt_{fit_on}", "objective": obj, "target": tgt,
                                 **dict(zip(["accuracy", "balanced_accuracy"] + FAIR, ev))})

assert worst < 1e-9, f"selection not reproduced: {worst}"
assert score_gap < 1e-5, f"scores not reproduced (bootstrap regeneration?): {score_gap}"
pd.DataFrame(rows).to_csv(a.out, index=False)
print(f"{a.trees}: sims {n_sims}, rows {len(rows)}, largest difference from stored selection {worst:.2e}, "
      f"largest score difference from saved float32 scores {score_gap:.1e}, {time.time() - t_start:.0f}s")
