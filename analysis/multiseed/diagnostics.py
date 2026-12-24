"""Two diagnostics from saved per-tree data, for every tree setting (no forest is refitted). Exploratory.

For one result file and every simulation (accuracy objective, trees scored on training rows):
  rates  accuracy, balanced accuracy, share predicted positive, and TPR and FPR by group on the test rows, for
         the full forest, Front 1, Fronts 1-3 and Top 10%, and for the constant rule that predicts the majority
         class of the training rows. Shows whether a gain is only a move towards one class.
  check  does the reliability of single-tree scores tell in advance where selection helps? The test rows are cut
         into halves A and B (stratified by label and group). rho_test: rank correlation over the trees between a
         tree's violation on the training rows and on all test rows. rho_A: the same on half A only, as a decision
         maker would measure it on a validation split. The gain is measured on half B, which rho_A never sees:
         violation of Front 1 minus the mean of random subsets of the same size, and minus the full forest.

Usage: python diagnostics.py TREES_NPZ OUT_CSV_GZ SETTING SEED
The repository root (src/, data/) is RF_ROOT if set, else two folders above this file.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("RF_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
from src.datasets import load_dataset                  # noqa: E402
from src.ensemble import compute_per_tree_scores        # noqa: E402
from src.forest import majority_vote                   # noqa: E402
from src.metrics import FAIRNESS_METRICS               # noqa: E402
from src.pareto import ParetoFrontier                  # noqa: E402

DRAWS = 50
trees_f, out_f, setting, seed = sys.argv[1:5]
t0 = time.time()
z = np.load(trees_f)
persim = np.load(trees_f.replace(".trees.npz", ".persim.npz"))
pkeys = {tuple(json.loads(k)): i for i, k in enumerate(persim["keys"])}
dsname = Path(trees_f).name[len("results_"):].rsplit("_", 1)[0]
ds = load_dataset(dsname, str(ROOT / "data"))
y_all = np.asarray(ds.y.values if hasattr(ds.y, "values") else ds.y)
s_all = np.asarray(ds.sensitive)
cols = [str(c) for c in z["score_columns"]]
perf_cols = [c for c in cols if c not in FAIRNESS_METRICS]
fair_cols = [c for c in cols if c in FAIRNESS_METRICS]
n_train, n_test = int(z["n_train"]), int(z["n_test"])


def rho(a, b):
    return np.nan if np.ptp(a) == 0 or np.ptp(b) == 0 else float(spearmanr(a, b)[0])


def rates(pred, y, s):
    pos, yp = pred == 1, y == 1
    r = {"accuracy": float((pred == y).mean()), "share_pos": float(pos.mean()),
         "balanced_accuracy": float((pos[yp].mean() + (~pos[~yp]).mean()) / 2)}
    for g in (0, 1):
        m = s == g
        r[f"tpr{g}"] = float(pos[m & yp].mean()); r[f"fpr{g}"] = float(pos[m & ~yp].mean())
    return r


rows, worst = [], 0.0
for sim in range(z["idx_train"].shape[0]):
    itr, ite = z["idx_train"][sim], z["idx_test"][sim]
    ytr, yte, st, se = y_all[itr], y_all[ite], s_all[itr], s_all[ite]
    P_tr = np.where(np.unpackbits(z["pred_train_bits"][sim], axis=-1, count=n_train).T.astype(bool), 1, -1).astype(np.int8)
    P_te = np.where(np.unpackbits(z["pred_test_bits"][sim], axis=-1, count=n_test).T.astype(bool), 1, -1).astype(np.int8)
    T = P_tr.shape[1]
    base = dict(setting=setting, seed=int(seed), dataset=dsname, sim=sim)
    rng = np.random.default_rng([int(z["sim_seeds"][sim]), 11])
    inA = np.zeros(n_test, dtype=bool)
    for yy in (-1, 1):
        for g in (0, 1):
            idx = rng.permutation(np.flatnonzero((yte == yy) & (se == g)))
            inA[idx[: len(idx) // 2]] = True
    B = ~inA
    score = lambda P, y, s: compute_per_tree_scores(P, y, s, fair_cols, performance_metrics=perf_cols)
    tr, te, teA = score(P_tr, ytr, st), score(P_te, yte, se), score(P_te[inA], yte[inA], se[inA])
    full = majority_vote(P_te)
    maj = 1 if (ytr == 1).mean() >= 0.5 else -1
    rows.append({**base, "part": "rates", "target": "", "rule": "full", "k": T, **rates(full, yte, se)})
    rows.append({**base, "part": "rates", "target": "", "rule": "constant", "k": 0, **rates(np.full(n_test, maj), yte, se),
                 "base0": float((yte[se == 0] == 1).mean()), "base1": float((yte[se == 1] == 1).mean()),
                 "n0": int((se == 0).sum()), "n1": int((se == 1).sum())})
    pa = perf_cols.index("accuracy")
    for tgt in fair_cols:
        f = FAIRNESS_METRICS[tgt]
        fc = len(perf_cols) + fair_cols.index(tgt)
        pts = tr[:, [pa, fc]]
        fronts = ParetoFrontier.get_all_fronts(pts)
        F1 = np.asarray(fronts[0], dtype=int)
        sel = {"front1": F1, "fronts13": np.concatenate(fronts[:3]).astype(int),
               "top10": np.asarray(ParetoFrontier.select_percentage(fronts, pts, 0.1, T), dtype=int)}
        for name, S in sel.items():
            v = majority_vote(P_te, S)
            rows.append({**base, "part": "rates", "target": tgt, "rule": name, "k": len(S), **rates(v, yte, se)})
            key = {"front1": ("fronts", 1), "fronts13": ("fronts", 3), "top10": ("percentage", 0.1)}[name]
            worst = max(worst, abs(persim["ens_fair"][pkeys[(T, *key, "accuracy", tgt)], sim] - f(yte, v, se)))
        vB = f(yte[B], majority_vote(P_te[B], F1), se[B])
        rand = [f(yte[B], majority_vote(P_te[B], rng.permutation(T)[: len(F1)]), se[B]) for _ in range(DRAWS)]
        rows.append({**base, "part": "check", "target": tgt, "rule": "front1", "k": len(F1),
                     "rho_test": rho(tr[:, fc], te[:, fc]), "rho_A": rho(tr[:, fc], teA[:, fc]),
                     "gain_rand_B": vB - float(np.mean(rand)), "gain_full_B": vB - f(yte[B], full[B], se[B])})

assert worst < 1e-9, f"selection not reproduced: {worst}"
pd.DataFrame(rows).to_csv(out_f, index=False)
print(f"{trees_f}: rows {len(rows)}, largest difference from stored selection {worst:.1e}, {time.time() - t0:.0f}s")
