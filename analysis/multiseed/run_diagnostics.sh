#!/bin/bash
# Run diagnostics.py over every trees.npz under the given result folders, N at a time, into OUT.
# Usage (from WORK): PY=... RF_ROOT=... bash run_diagnostics.sh N OUT DIR [DIR ...]
N=$1; OUT=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
export HERE PY OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
for d in "$@"; do find "$d" -name "*.trees.npz"; done | sort | while read f; do
  setting=$(basename $(dirname $(dirname "$f"))); seed=$(basename $(dirname "$f")); seed=${seed#seed}
  ds=$(basename "$f"); ds=${ds#results_}; ds=${ds%_*}
  o="$OUT/${setting}_${seed}_${ds}.csv.gz"
  [ -f "$o" ] || echo "$f $o $setting $seed"
done | xargs -P "$N" -n 4 bash -c 'nice -n 5 "$PY" "$HERE/diagnostics.py" "$0" "$1.part.gz" "$2" "$3" 2>&1 | grep -v "\[INFO\]" ; [ -f "$1.part.gz" ] && mv "$1.part.gz" "$1"'
echo "$(date "+%F %T") all done"
