#!/usr/bin/env bash
set -eo pipefail
phase=$1
data=$2
run=$3
out=$4
workspace=${BIT_WORKSPACE:-$HOME/remotecode-bit}
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
method="$workspace/UnbiasedSurfel"
source "$workspace/InstantGS-repro/activate.sh"
export PYTHONPATH="$method/upstream:$method/python:$workspace/FastGS/python:$workspace/InfiniSplat-v2/python:$workspace/FasterGS/python"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
cd "$method/upstream"
case "$phase" in
    train)
        python "$scripts/render_unbiased_surfel_tum.py" -s "$data" --stage "$run/tum"
        python train.py -s "$run/tum" -m "$run" -r 1 --eval --iterations 30000 \
            --test_iterations -1 --save_iterations 30000 --port 0
        ;;
    test)
        python "$scripts/render_unbiased_surfel_tum.py" -s "$run/tum" -m "$run" \
            -r 1 --eval --data_device cpu --output "$out/native"
        export PYTHONPATH="$workspace/InstantGS-repro/src:$workspace/InfiniSplat-v2/python:$workspace/FastGS/python"
        export TORCH_EXTENSIONS_DIR="$workspace/InfiniSplat-v2/torch_extensions"
        cd "$workspace/InstantGS-repro/src"
        python "$scripts/score_tum_rgbd.py" "$data" "$out/native" "$out" --native
        ;;
    *)
        echo "Expected train or test" >&2
        exit 2
        ;;
esac
