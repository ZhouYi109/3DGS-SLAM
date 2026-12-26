#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
iterations=${2:-30000}
out="$fast_root/runs/${1:-E037}"
source_data=${3:-$HOME/remotecode-bit/datasets/mid360/E036}
data="$fast_root/data/${1:-E037}"
if [[ ! -s "$data/sparse/0/points3D.ply" ]]; then
    python "$fast_root/prepare.py" "$source_data" "$data"
fi
mkdir -p "$fast_root/runs"
mkdir "$out"
time python -u train.py -s "$data" -m "$out" --eval --iterations "$iterations" \
    --checkpoint_iterations 0 --save_iterations "$iterations" > "$out/train.log" 2>&1
time python -u render.py -m "$out" --skip_train > "$out/render.log" 2>&1
test -s "$out/point_cloud/iteration_$iterations/point_cloud.ply"
