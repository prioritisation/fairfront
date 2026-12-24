#!/bin/bash
# OOB selection scores. Run ablation jobs ("<setting> <seed>" per line of $1), $2 at a time.
# Usage: bash run_grid_oob.sh JOBS_FILE N_PARALLEL PYTHON  (JOBS_FILE relative to the repository root, or absolute)
# Each job: 5 datasets x 30 simulations, accuracy and balanced-accuracy
# objectives, per-tree data saved; output in results_ablation_oob/<setting>/seed<seed>/.
JOBS=$1; N=$2; PY=$3
cd "$(dirname "$0")/../../.." || exit 1   # repository root
mkdir -p results_ablation_oob logs/ablation_oob

run_one() {
  set_name=$1; seed=$2; PY=$3
  case $set_name in
    none)         flags="" ;;
    leaf5)        flags="--min-samples-leaf 5" ;;
    leaf25)       flags="--min-samples-leaf 25" ;;
    leaf100)      flags="--min-samples-leaf 100" ;;
    depth3)       flags="--max-depth 3" ;;
    depth5)       flags="--max-depth 5" ;;
    depth10)      flags="--max-depth 10" ;;
    depth5_leaf5) flags="--max-depth 5 --min-samples-leaf 5" ;;
    *) echo "unknown setting $set_name"; return 1 ;;
  esac
  out=results_ablation_oob/$set_name/seed$seed
  if [ -f "$out/DONE" ]; then echo "skip $set_name $seed (done)"; return 0; fi
  mkdir -p "$out"
  echo "$(date '+%F %T') start $set_name $seed"
  nice -n 10 "$PY" scripts/precompute_results.py \
    --datasets compas adult lsac_new tcred hmda \
    --perf-metrics accuracy balanced_accuracy \
    --seed "$seed" --n-jobs 1 --save-trees --selection-scores oob $flags \
    --results-dir "$out" > "logs/ablation_oob/${set_name}_seed$seed.log" 2>&1 < /dev/null \
    && touch "$out/DONE" \
    && echo "$(date '+%F %T') done  $set_name $seed" \
    || echo "$(date '+%F %T') FAILED $set_name $seed"
}
export -f run_one

xargs -P "$N" -L 1 bash -c 'run_one "$0" "$1" "'"$PY"'"' < "$JOBS"
echo "$(date '+%F %T') all jobs finished"
