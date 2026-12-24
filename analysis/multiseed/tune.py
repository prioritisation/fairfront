"""Tuning rule, fixed in advance: per split, the tree setting whose standard forest has the best
out-of-bag accuracy on the training rows (ties to the earliest setting in ORDER).
Reads every trees.npz under the given roots; writes tuned.csv (dataset, seed, sim, setting, oob_accuracy)
and oob_accuracy_all.csv. Out-of-bag votes as in posthoc.py (ties count as +1 there and here)."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]  # repository root (holds src/ and data/)
sys.path.insert(0, str(ROOT))
from src.datasets import load_dataset  # noqa: E402

ORDER = ["none", "leaf5", "leaf25", "leaf100", "depth3", "depth5", "depth10", "depth5_leaf5"]


def one(f):
    parts = f.split(os.sep); setting, seed = parts[-3], int(parts[-2][4:])
    ds = os.path.basename(f)[len("results_"):].rsplit("_", 1)[0]
    z = np.load(f); y = np.asarray(load_dataset(ds, str(ROOT / "data")).y)
    n_train = int(z["n_train"]); out = []
    for sim in range(z["idx_train"].shape[0]):
        btr = np.unpackbits(z["pred_train_bits"][sim], axis=-1, count=n_train).T.astype(bool)
        T = btr.shape[1]; rng = np.random.default_rng(int(z["sim_seeds"][sim]))
        oob = np.ones((n_train, T), dtype=bool)
        for t in range(T):
            oob[rng.choice(n_train, size=n_train, replace=True), t] = False
            rng.integers(0, 2**31 - 1)
        n_oob = oob.sum(1); pos = (btr & oob).sum(1)
        share = np.where(n_oob > 0, pos / np.maximum(n_oob, 1), btr.mean(1))
        vote = np.where(share * 2 >= 1, 1, -1)
        out.append(dict(dataset=ds, seed=seed, sim=sim, setting=setting,
                        oob_accuracy=float(np.mean(vote == y[z["idx_train"][sim]]))))
    return out


files = [f for r in sys.argv[1:] for f in glob.glob(os.path.join(r, "*", "seed*", "*.trees.npz"))]
rows = [x for res in Parallel(n_jobs=2)(delayed(one)(f) for f in sorted(files)) for x in res]
d = pd.DataFrame(rows); d.to_csv("oob_accuracy_all.csv", index=False)
d["order"] = d.setting.map(ORDER.index)
t = d.sort_values(["oob_accuracy", "order"], ascending=[False, True]).groupby(["dataset", "seed", "sim"], as_index=False).first()
t[["dataset", "seed", "sim", "setting", "oob_accuracy"]].to_csv("tuned.csv", index=False)
print(len(files), "files;", len(t), "splits")
print(t.groupby("dataset").setting.value_counts().unstack(fill_value=0).reindex(columns=ORDER, fill_value=0).to_string())
