#!/bin/bash
# Run fairlearn_eg.py once per split of the main comparison (tuned setting of each split), N at a time,
# first seed first and the slowest datasets first within a seed, into OUT (one file per split).
# Finished splits are skipped, so the script can be restarted. The trees files are looked up in each
# folder of TREES_DIRS (space-separated, default results_ablation); a split whose file is missing is
# reported and skipped.
# Usage (from the folder that holds the trees folders):
#   PY=... TREES_DIRS="dir1 dir2" TUNED=tuned.csv SCRIPT=fairlearn_eg.py SEEDS="s1 s2" NICE=10 \
#     bash run_fairlearn.sh N OUT
# SEEDS (optional) limits the run to those seeds, so that machines without a shared disk can split the work.
# SKIP_PAIRS (optional, space-separated SEED_DATASET, e.g. "20262930_hmda") leaves those out, to split one seed.
N=$1; OUT=$2
PY=${PY:-python3}
TREES_DIRS=${TREES_DIRS:-results_ablation}
TUNED=${TUNED:-tuned.csv}
SCRIPT=${SCRIPT:-fairlearn_eg.py}
NICE=${NICE:-10}
export PY TUNED SCRIPT NICE
mkdir -p "$OUT"
tail -n +2 "$TUNED" | awk -F, -v seeds="${SEEDS:-}" '
  BEGIN { n = split(seeds, a, " "); for (i = 1; i <= n; i++) keep[a[i]] = 1 }
  n == 0 || ($2 in keep) {o = ($1=="hmda")?0:($1=="tcred")?1:($1=="adult")?2:($1=="lsac_new")?3:4; print $2, o, $1, $3, $4}' \
  | sort -k1,1n -k2,2n -k4,4n | while read seed o ds sim setting; do
  out="$OUT/${seed}_${ds}_${sim}.csv.gz"
  [ -f "$out" ] && continue
  case " ${SKIP_PAIRS:-} " in *" ${seed}_${ds} "*) continue ;; esac
  f=""
  for d in $TREES_DIRS; do
    for c in "$d/$setting/seed$seed/results_${ds}_"*.trees.npz; do [ -f "$c" ] && f=$c && break 2; done
  done
  if [ -z "$f" ]; then echo "missing trees file: $setting seed $seed $ds (split $sim)" >&2; continue; fi
  echo "$f $out $setting $seed $sim"
done | xargs -P "$N" -n 5 bash -c 'nice -n "$NICE" "$PY" "$SCRIPT" "$0" "$1.part.gz" "$2" "$3" --tuned "$TUNED" --sim "$4" 2>&1 | grep -v -e "\[INFO\]" -e RuntimeWarning; [ -f "$1.part.gz" ] && mv "$1.part.gz" "$1"'
echo "$(date "+%F %T") all done"
