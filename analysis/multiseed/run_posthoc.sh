#!/bin/bash
# Run posthoc.py over every trees.npz under ROOT_DIR ($1), N at a time ($2), output to OUT ($3); extra args ($4...) passed on.
ROOT_DIR=$1; N=$2; OUT=$3; shift 3; EXTRA="$*"
# Paths are relative to WORK (default: the current folder). PY: the Python to use (default python3).
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
export HERE PY
cd "${WORK:-.}" || exit 1
mkdir -p "$OUT"
find "$ROOT_DIR" -name "*.trees.npz" | sort | while read f; do
  setting=$(basename $(dirname $(dirname "$f"))); seed=$(basename $(dirname "$f")); seed=${seed#seed}
  ds=$(basename "$f"); ds=${ds#results_}; ds=${ds%_*}
  o="$OUT/${setting}_${seed}_${ds}.csv.gz"
  [ -f "$o" ] || echo "$f $o $setting $seed"
done | xargs -P "$N" -n 4 bash -c 'nice -n 5 "$PY" "$HERE/posthoc.py" "$0" "$1.part.gz" "$2" "$3" '"$EXTRA"' 2>&1 | grep -v "\[INFO\]" ; [ -f "$1.part.gz" ] && mv "$1.part.gz" "$1"'
echo "$(date "+%F %T") all done"
