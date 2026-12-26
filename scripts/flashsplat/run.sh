#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
set -u
grouping="$HOME/remotecode-bit/GaussianGrouping"
run=${1:-E048}
if (($#)); then shift; fi
map="$grouping/runs/E047/point_cloud/iteration_7000/point_cloud.ply"
points=867056
if [[ ${1:-} == --fastgs ]]; then
    shift
    map="$HOME/remotecode-bit/FastGS/runs/E038/point_cloud/iteration_30000/point_cloud.ply"
    points=205635
fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
TIMEFORMAT='process_wall_seconds=%R'
time python -u "$flash_root/benchmark.py" \
    "$grouping/data/mid360-lm-uncapped" "$HOME/remotecode-bit/datasets/mid360/E038" \
    "$map" "$flash_root/runs/$run" --expected-points "$points" "$@"
