#!/usr/bin/env bash
set -eo pipefail

root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
out=$1
scripts=$root/slam-deploy/mid360_gs
instant=$root/InstantGS-repro
ckpt=$root/Gaussian-LIC2/official/src/Gaussian-LIC/ckpt
TIMEFORMAT='%R'
export PYTHONUNBUFFERED=1
mkdir "$out"

train_variant() {
    local variant=$1 target=$out/$1
    source "$instant/activate.sh"
    export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/FasterGS/python"
    local lib=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64
    local loader=$lib/ld-linux-x86-64.so.2
    local python_bin=$CONDA_PREFIX/bin/python
    local training_script=$instant/src/train.py source_data=$data
    local init_args=()

    if [[ $variant != raw ]]; then
        source_data=$target/seed
        { time "$python_bin" "$scripts/predict_tum_spnet.py" "$data" "$ckpt" "$ckpt/Large_300.pth" "$target/spnet" \
            --stride 6 > "$target/spnet.log" 2>&1; } 2> "$target/spnet.seconds"
        { time "$python_bin" "$scripts/prepare_tum_surface_seed.py" "$data" "$target/spnet" "$source_data" \
            > "$target/seed.log" 2>&1; } 2> "$target/seed.seconds"
    fi
    if [[ $variant == surface ]]; then
        training_script=$scripts/train_instant_surface.py
        init_args=(--surface-init "$source_data/surface.npz" --surface-report "$target/initial-shapes.json")
    fi
    { time "$loader" --library-path "$lib:$LD_LIBRARY_PATH" "$python_bin" -u "$training_script" "${init_args[@]}" \
        -s "$source_data" -m "$target" --eval --quiet > "$target/train.log" 2>&1; } 2> "$target/train.seconds"
}

run_variant() {
    local variant=$1 target=$out/$1
    (train_variant "$variant")
    local model=$target/point_cloud/iteration_1000/point_cloud.ply
    test -s "$model"
    (
        source "$root/FastGS/runtime.sh"
        export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
        export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
        { time python "$scripts/score_tum_rgbd.py" "$data" "$model" "$target" \
            > "$target/test.log" 2>&1; } 2> "$target/test.seconds"
    )
}

for variant in raw fused surface; do
    mkdir "$out/$variant"
    { time run_variant "$variant"; } 2> "$out/$variant/total.seconds"
done

source "$root/FastGS/runtime.sh"
export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
python "$scripts/audit_tum_depth.py" "$data" "$out/depth" --export-depth \
    "raw=$out/raw/point_cloud/iteration_1000/point_cloud.ply" \
    "fused=$out/fused/point_cloud/iteration_1000/point_cloud.ply" \
    "surface=$out/surface/point_cloud/iteration_1000/point_cloud.ply"
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/fixed-mask" "$data/results/E275/inputs" \
    "raw=$out/depth/depth/raw" "fused=$out/depth/depth/fused" "surface=$out/depth/depth/surface"
