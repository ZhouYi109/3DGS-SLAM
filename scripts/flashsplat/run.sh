#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
set -u
grouping="$HOME/remotecode-bit/GaussianGrouping"
run=${1:-E048}
if (($#)); then shift; fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
TIMEFORMAT='process_wall_seconds=%R'
time python -u "$flash_root/benchmark.py" \
    "$grouping/data/mid360-lm-uncapped" "$HOME/remotecode-bit/datasets/mid360/E038" \
    "$grouping/runs/E047/point_cloud/iteration_7000/point_cloud.ply" \
    "$flash_root/runs/$run" "$@"
