"""Tests the conjecture in the sensitivity section: with fully grown trees, training-row scores cannot separate
trees, so out-of-bag scores should help most there. For each fixed tree setting (not tuned), Front 1, accuracy
objective: Front 1 minus random subsets of the same size, training scores against out-of-bag scores.
BH over all 2 x 8 x 35 = 560 cells of this comparison. Usage: python oob_by_setting.py [WORK]  (after aggregate.py)
WORK is the folder holding posthoc/ (inputs) and tables/ (outputs); default: the current folder."""
import io, contextlib, runpy, os, sys
from pathlib import Path
WORK = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
os.chdir(WORK)
sys.argv[1:] = [WORK]  # aggregate.py reads the same WORK
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(Path(__file__).resolve().parent / "aggregate.py"))
table, tr, oo, ORDER, bh = g["table"], g["tr"], g["oo"], g["ORDER"], g["bh"]

rows = []
for scores, src in (("train", tr), ("oob", oo)):
    for s in ORDER:
        t = table(src, tr, tuned_only=False, setting=s)
        t["scores"], t["setting"] = scores, s
        rows.append(t)
a = pd.concat(rows, ignore_index=True)
a["p_rand_bh"] = bh(a.p_vs_rand)
a.to_csv("tables/oob_by_setting.csv", index=False)

pd.set_option("display.width", 250)
print("Mean over 7 metrics of (Front 1 minus random subsets of same size) violation; [cells better, worse at BH 5%]")
for ds in a.dataset.unique():
    print("\n", ds)
    for s in ORDER:
        out = []
        for sc in ("train", "oob"):
            c = a[(a.dataset == ds) & (a.setting == s) & (a.scores == sc)]
            sig = c.p_rand_bh < 0.05
            out.append(f"{sc:5s} {c.d_vs_rand.mean():+.4f} [{int((sig & (c.d_vs_rand < 0)).sum())},{int((sig & (c.d_vs_rand > 0)).sum())}]"
                       f" acc {c.d_acc.mean():+.4f}")
        print(f"  {s:13s} " + "   ".join(out))
for sc in ("train", "oob"):
    c = a[a.scores == sc]; sig = c.p_rand_bh < 0.05
    print(f"\n{sc}: better than random in {int((sig & (c.d_vs_rand < 0)).sum())} of {len(c)} cells, worse in {int((sig & (c.d_vs_rand > 0)).sum())}")
