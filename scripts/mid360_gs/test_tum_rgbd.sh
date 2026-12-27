#!/usr/bin/env bash
set -eo pipefail
root=$HOME/remotecode-bit
run=$2
case "$1" in
    lm) model=$root/lightning-lm/runs/$run/map/point_cloud.ply ;;
    lic) model=$root/Gaussian-LIC2/runs/$run/map/point_cloud.ply ;;
    instant) model=$root/InstantGS-repro/runs/$run/point_cloud/iteration_1000/point_cloud.ply ;;
    fastgs) model=$root/FastGS/runs/$run/point_cloud/iteration_30000/point_cloud.ply ;;
    *) exit 2 ;;
esac
source "$root/FastGS/runtime.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
python -u "$root/slam-deploy/mid360_gs/score_tum_rgbd.py" "$3" "$model" "$4"
