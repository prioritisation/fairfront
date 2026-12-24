"""Integrity check of the fairlearn_eg.py result files (standard library only).
Usage: python check_fairlearn_results.py RESULTS_DIR TUNED_CSV
Each SEED_DATASET_SIM.csv.gz must decompress fully (gzip CRC), have the 18 expected columns, exactly
the 10 (method, target) rows, seed/dataset/sim equal to its file name, the setting that tuned.csv gives
for that split, and finite numbers in range. Prints one line per bad file and a summary."""
import csv, gzip, io, math, os, re, sys, time
from collections import Counter

d, tuned_path = sys.argv[1], sys.argv[2]
COLS = ("setting,seed,dataset,sim,method,target,n_iter,n_forests_used,fit_seconds,accuracy,"
        "balanced_accuracy,accuracy_difference,statistical_parity,equal_opportunity,equalized_odds,"
        "fpr_difference,precision_difference,recall_difference").split(",")
TARGETS = ["accuracy_difference", "statistical_parity", "equal_opportunity", "equalized_odds", "fpr_difference"]
PAIRS = {(m, t) for m in ("eg_rand", "eg_det") for t in TARGETS}
UNIT = COLS[9:]  # accuracy ... recall_difference, all in [0, 1]

tuned = {}
with open(tuned_path, newline="") as f:
    for r in csv.DictReader(f):
        tuned[(r["dataset"], r["seed"], r["sim"])] = r["setting"]

ok, bad, other = 0, [], []
per = Counter()
for name in sorted(os.listdir(d)):
    p = os.path.join(d, name)
    m = re.fullmatch(r"(\d+)_(.+)_(\d+)\.csv\.gz", name)
    if not m:
        other.append(name)
        continue
    seed, ds, sim = m.groups()
    err = []
    try:
        raw = gzip.open(p, "rb").read()          # reads to the end: CRC and length are checked
        rows = list(csv.reader(io.StringIO(raw.decode())))
    except Exception as e:
        bad.append((name, f"unreadable: {type(e).__name__}: {e}"))
        continue
    if not rows or rows[0] != COLS:
        err.append("header differs")
    else:
        body = [dict(zip(COLS, r)) for r in rows[1:]]
        if len(body) != 10 or any(len(r) != len(COLS) for r in rows[1:]):
            err.append(f"{len(body)} rows (want 10)")
        if {(r["method"], r["target"]) for r in body} != PAIRS:
            err.append("method/target rows differ")
        for r in body:
            if (r["seed"], r["dataset"], r["sim"]) != (seed, ds, sim):
                err.append(f"row says {r['seed']} {r['dataset']} {r['sim']}"); break
        want = tuned.get((ds, seed, sim))
        got = {r["setting"] for r in body}
        if want is None:
            err.append("split not in tuned.csv")
        elif got != {want}:
            err.append(f"setting {sorted(got)} but tuned.csv says {want}")
        for r in body:
            try:
                v = {c: float(r[c]) for c in COLS[6:]}
            except ValueError:
                err.append("non-numeric value"); break
            if any(not math.isfinite(x) for x in v.values()):
                err.append("NaN/inf value"); break
            if any(not 0 <= v[c] <= 1 for c in UNIT):
                err.append("metric outside [0,1]"); break
            if v["n_iter"] < 1 or v["n_forests_used"] < 1 or v["fit_seconds"] <= 0:
                err.append("n_iter/n_forests_used/fit_seconds not positive"); break
    if err:
        bad.append((name, "; ".join(dict.fromkeys(err))))
    else:
        ok += 1
        per[f"{seed}_{ds}"] += 1

print(f"{d}: {ok} good, {len(bad)} bad, other files: {other if other else 'none'}")
for n, e in bad:
    print(f"  BAD {n}: {e}  (modified {time.strftime('%F %T', time.localtime(os.path.getmtime(os.path.join(d, n))))})")
print("  good per seed_dataset: " + ", ".join(f"{k}={v}" for k, v in sorted(per.items())))
