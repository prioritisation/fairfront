"""Further baselines and checks from saved per-tree data (no forest is refitted). Added 9 December 2026
after the pre-submission review; not in the analysis plan, so every result here is exploratory.

For one result file (<result>.trees.npz + .persim.npz) and every simulation whose tuned setting
(tuned.csv, from aggregate.py) is this file's setting, accuracy objective, trees scored on training rows,
for each of the 7 fairness metrics:
  f1        Front 1 of the paper, reproduced from the saved predictions (checked against the stored value);
            also the share of test rows whose vote is tied (resolved by the first tree of the subset).
  rank_w    the k trees with the best weighted score (1-w)*a - w*f, with a (accuracy) and f (violation)
            min-max scaled over the 200 trees, k = size of Front 1, w = 0, 0.1, ..., 1
            (w = 0: most accurate trees, w = 1: fairest trees).
  greedy_l  forward selection without replacement (Caruana et al. 2004) of k = size of Front 1 trees,
            each step adding the tree that most increases training accuracy - l * training violation of
            the ensemble vote, l = 1 and 3.
  dthr_e    deterministic group thresholds on the forest's vote share: one threshold per group, chosen on
            out-of-bag vote shares to maximise out-of-bag accuracy subject to violation <= e, then applied
            to the test vote share; e = 0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 1 (1: no constraint).
  rel       per-tree score reliability: Spearman correlation over the 200 trees between each tree's
            training-row score and its test score, and between its out-of-bag score and its test score,
            for accuracy and for the metric.

Usage: python extra_baselines.py TREES_NPZ OUT_CSV_GZ SETTING SEED TUNED_CSV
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
from src.metrics import evaluate as evaluate_metrics, FAIRNESS_METRICS  # noqa: E402
from src.pareto import ParetoFrontier                  # noqa: E402

FAIR = list(FAIRNESS_METRICS)
W = [round(0.1 * i, 1) for i in range(11)]
LAMBDAS = [1.0, 3.0]
EPS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 1.0]
GRID = np.append(np.linspace(0, 1, 201), 1.01)   # vote-share thresholds; 1.01 predicts all negative

trees_f, out_f, setting, seed, tuned_f = sys.argv[1:6]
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
tuned = pd.read_csv(tuned_f)
keep = set(tuned[(tuned.dataset == dsname) & (tuned.seed == int(seed)) & (tuned.setting == setting)].sim)


def counts(pos, y, s):
    """Per-group confusion counts for each column of pos (n x C bool). Returns dict of arrays (C,)."""
    c = {}
    for g in (0, 1):
        m = s == g
        yp, yn = m & (y == 1), m & (y == -1)
        c[f"tp{g}"] = pos[yp].sum(0); c[f"fn{g}"] = yp.sum() - c[f"tp{g}"]
        c[f"fp{g}"] = pos[yn].sum(0); c[f"tn{g}"] = yn.sum() - c[f"fp{g}"]
    return c


def metrics_from_counts(c):
    """Accuracy and the 7 fairness metrics, exactly as src.metrics defines them."""
    def div(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        return np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)
    r = {}
    for g in (0, 1):
        tp, fp, fn, tn = (np.asarray(c[f"{k}{g}"], float) for k in ("tp", "fp", "fn", "tn"))
        tot = tp + fp + fn + tn
        r[g] = dict(acc=div(tp + tn, tot), tpr=div(tp, tp + fn), fpr=div(fp, fp + tn), ppv=div(tp, tp + fp),
                    npv=div(tn, tn + fn), pr=div(tp + fp, tot))
    n = sum(np.asarray(c[f"{k}{g}"], float) for k in ("tp", "fp", "fn", "tn") for g in (0, 1))
    out = {"accuracy": (c["tp0"] + c["tn0"] + c["tp1"] + c["tn1"]) / n}
    d = lambda k: np.abs(r[1][k] - r[0][k])
    out.update(accuracy_difference=d("acc"), statistical_parity=d("pr"), equal_opportunity=d("tpr"),
               equalized_odds=np.maximum(d("tpr"), d("fpr")), fpr_difference=d("fpr"),
               precision_difference=d("ppv"), recall_difference=d("npv"))
    return out


def vote(P, S):
    tot = P[:, S].sum(1)
    return np.where(tot > 0, 1, np.where(tot < 0, -1, P[:, S[0]]))


rows, worst, checked = [], 0.0, 0
for sim in range(z["idx_train"].shape[0]):
    if sim not in keep:
        continue
    sim_seed = int(z["sim_seeds"][sim])
    itr, ite = z["idx_train"][sim], z["idx_test"][sim]
    ytr, yte, st, se = y_all[itr], y_all[ite], s_all[itr], s_all[ite]
    btr = np.unpackbits(z["pred_train_bits"][sim], axis=-1, count=n_train).T.astype(bool)
    bte = np.unpackbits(z["pred_test_bits"][sim], axis=-1, count=n_test).T.astype(bool)
    P_tr = np.where(btr, 1, -1).astype(np.int8); P_te = np.where(bte, 1, -1).astype(np.int8)
    T = P_tr.shape[1]
    base = dict(setting=setting, seed=int(seed), dataset=dsname, sim=sim)

    rng = np.random.default_rng(sim_seed)            # bootstraps exactly as RandomForestTransparent.fit
    oob = np.ones((n_train, T), dtype=bool)
    for t in range(T):
        oob[rng.choice(n_train, size=n_train, replace=True), t] = False
        rng.integers(0, 2**31 - 1)
    n_oob = oob.sum(1)
    share_oob = np.where(n_oob > 0, (btr & oob).sum(1) / np.maximum(n_oob, 1), btr.mean(1))
    share_te = bte.mean(1)

    per_tree = compute_per_tree_scores(P_tr, ytr, st, fair_cols, performance_metrics=perf_cols)
    per_test = compute_per_tree_scores(P_te, yte, se, fair_cols, performance_metrics=perf_cols)
    per_oob = compute_per_tree_scores(P_tr, ytr, st, fair_cols, performance_metrics=perf_cols, oob_mask=oob)
    pa = perf_cols.index("accuracy")

    # deterministic thresholds: OOB counts for every pair of group thresholds, shared by all metrics
    pos_g = {g: share_oob[st == g][:, None] >= GRID[None, :] for g in (0, 1)}
    cg = {}
    for g in (0, 1):
        yg = ytr[st == g]
        tp = pos_g[g][yg == 1].sum(0); fp = pos_g[g][yg == -1].sum(0)
        cg[g] = dict(tp=tp, fp=fp, fn=(yg == 1).sum() - tp, tn=(yg == -1).sum() - fp)
    pair = {f"{k}0": cg[0][k][:, None] * np.ones((1, len(GRID))) for k in ("tp", "fp", "fn", "tn")}
    pair.update({f"{k}1": np.ones((len(GRID), 1)) * cg[1][k][None, :] for k in ("tp", "fp", "fn", "tn")})
    pm = metrics_from_counts(pair)

    for tgt in fair_cols:
        fc = len(perf_cols) + fair_cols.index(tgt)
        a, f = per_tree[:, pa], per_tree[:, fc]
        F1 = ParetoFrontier.get_all_fronts(per_tree[:, [pa, fc]])[0].astype(int)
        k = len(F1)
        e = evaluate_metrics(yte, majority_vote(P_te, F1), se)
        stored = persim["ens_fair"][pkeys[(T, "fronts", 1, "accuracy", tgt)], sim]
        worst = max(worst, abs(stored - e[tgt])); checked += 1
        mc = metrics_from_counts(counts((majority_vote(P_te, F1) == 1)[:, None], yte, se))
        worst = max(worst, max(abs(float(mc[m][0]) - e[m]) for m in ["accuracy"] + FAIR))  # count formulas
        ties = float((P_te[:, F1].sum(1) == 0).mean())
        rows.append({**base, "target": tgt, "method": "f1", "param": "", "k": k, "accuracy": e["accuracy"],
                     "v": e[tgt], "tie_share": ties})

        an = (a - a.min()) / (a.max() - a.min()) if a.max() > a.min() else np.zeros_like(a)
        fn_ = (f - f.min()) / (f.max() - f.min()) if f.max() > f.min() else np.zeros_like(f)
        for w in W:
            S = np.argsort(-((1 - w) * an - w * fn_), kind="stable")[:k]
            e = evaluate_metrics(yte, majority_vote(P_te, S), se)
            rows.append({**base, "target": tgt, "method": "rank", "param": w, "k": k,
                         "accuracy": e["accuracy"], "v": e[tgt]})

        for lam in LAMBDAS:
            S, tot = [], np.zeros(n_train, dtype=np.int32)
            for step in range(k):
                cand = np.setdiff1d(np.arange(T), S)
                if S:
                    sums = tot[:, None] + P_tr[:, cand]
                    pred = np.where(sums > 0, 1, np.where(sums < 0, -1, P_tr[:, [S[0]]]))
                else:
                    pred = P_tr[:, cand]
                m = metrics_from_counts(counts(pred == 1, ytr, st))
                best = cand[int(np.argmax(m["accuracy"] - lam * m[tgt]))]
                S.append(int(best)); tot += P_tr[:, best]
            e = evaluate_metrics(yte, majority_vote(P_te, np.array(S)), se)
            rows.append({**base, "target": tgt, "method": "greedy", "param": lam, "k": k,
                         "accuracy": e["accuracy"], "v": e[tgt]})

        for eps in EPS:
            ok = pm[tgt] <= eps + 1e-12
            if not ok.any():
                continue
            score = np.where(ok, pm["accuracy"], -1.0)
            i0, i1 = np.unravel_index(int(np.argmax(score)), score.shape)
            th = np.where(se == 0, GRID[i0], GRID[i1])
            pred = np.where(share_te >= th, 1, -1)
            e = evaluate_metrics(yte, pred, se)
            rows.append({**base, "target": tgt, "method": "dthr", "param": eps, "k": T,
                         "accuracy": e["accuracy"], "v": e[tgt]})

        rows.append({**base, "target": tgt, "method": "rel", "param": "", "k": T,
                     "rho_acc_train": spearmanr(per_tree[:, pa], per_test[:, pa])[0],
                     "rho_v_train": spearmanr(per_tree[:, fc], per_test[:, fc])[0],
                     "rho_acc_oob": spearmanr(per_oob[:, pa], per_test[:, pa])[0],
                     "rho_v_oob": spearmanr(per_oob[:, fc], per_test[:, fc])[0]})

assert worst < 1e-9, f"Front 1 not reproduced: {worst}"
pd.DataFrame(rows).to_csv(out_f, index=False)
print(f"{trees_f}: tuned sims {len(keep)}, Front 1 checked {checked} times, largest difference {worst:.1e}, "
      f"rows {len(rows)}, {time.time() - t0:.0f}s")
