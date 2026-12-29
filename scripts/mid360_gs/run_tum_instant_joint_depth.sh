#!/usr/bin/env bash
set -eo pipefail

root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
scripts=$root/slam-deploy/mid360_gs
instant=$root/InstantGS-repro
stage=$1
out=$2
completion=$3
seed=$data/results/E281/repeat/surface/seed
TIMEFORMAT='%R'
export PYTHONUNBUFFERED=1
mkdir "$out"

(
    source "$root/FastGS/runtime.sh"
    export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
    export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
    { time python -c 'from gsplat.cuda._backend import _C; assert _C is not None' \
        > "$out/gsplat-warmup.log" 2>&1; } 2> "$out/gsplat-warmup.seconds"
)

train_variant() (
    variant=$1
    target=$out/$variant
    source "$instant/activate.sh"
    cd "$stage"
    export PYTHONPATH="$stage:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/FasterGS/python"
    export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
    export TORCH_CUDA_ARCH_LIST=8.9
    export MAX_JOBS=${MAX_JOBS:-4}
    export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
    export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
    lib=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64
    entry=train_instant_surface.py
    depth_args=()
    if [[ $variant != rgb ]]; then
        entry=train_instant_depth.py
        depth_args=(--training-depth "$data" --depth-report "$target/depth-training.json")
    fi
    if [[ $variant == full ]]; then
        depth_args+=(--completion "$completion")
    fi
    { time "$lib/ld-linux-x86-64.so.2" --library-path "$lib:$LD_LIBRARY_PATH" \
        "$CONDA_PREFIX/bin/python" -u "$scripts/$entry" "${depth_args[@]}" \
        --surface-init "$seed/surface.npz" --surface-report "$target/initial-shapes.json" \
        -s "$seed" -m "$target" --eval --quiet > "$target/train.log" 2>&1; } 2> "$target/train.seconds"
)

score_variant() (
    target=$out/$1
    model=$target/point_cloud/iteration_1000/point_cloud.ply
    test -s "$model"
    source "$root/FastGS/runtime.sh"
    export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
    export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
    { time python "$scripts/score_tum_rgbd.py" "$data" "$model" "$target" \
        > "$target/test.log" 2>&1; } 2> "$target/test.seconds"
)

run_variant() {
    train_variant "$1"
    score_variant "$1"
}

models=()
audit=()
for variant in rgb observed full; do
    mkdir "$out/$variant"
    { time run_variant "$variant"; } 2> "$out/$variant/total.seconds"
    models+=("$variant=$out/$variant/point_cloud/iteration_1000/point_cloud.ply")
    audit+=("$variant=$out/depth/depth/$variant")
done

source "$root/FastGS/runtime.sh"
export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
python "$scripts/audit_tum_depth.py" "$data" "$out/depth" --export-depth "${models[@]}"
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/fixed-mask" \
    "$data/results/E275/inputs" "${audit[@]}"
