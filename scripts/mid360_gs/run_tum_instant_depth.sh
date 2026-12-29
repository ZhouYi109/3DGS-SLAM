#!/usr/bin/env bash
set -eo pipefail

root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
out=$1
seed=$data/results/E281/repeat/surface/seed
scripts=$root/slam-deploy/mid360_gs
instant=$root/InstantGS-repro
ckpt=$root/Gaussian-LIC2/official/src/Gaussian-LIC/ckpt
checkpoint=$out/native/point_cloud/iteration_1000/point_cloud.ply
TIMEFORMAT='%R'
export PYTHONUNBUFFERED=1
mkdir "$out" "$out/native"

(
    source "$instant/activate.sh"
    export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/FasterGS/python"
    lib=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64
    { time "$lib/ld-linux-x86-64.so.2" --library-path "$lib:$LD_LIBRARY_PATH" \
        "$CONDA_PREFIX/bin/python" -u "$scripts/train_instant_surface.py" \
        --surface-init "$seed/surface.npz" --surface-report "$out/native/initial-shapes.json" \
        -s "$seed" -m "$out/native" --eval --quiet > "$out/native/train.log" 2>&1; } 2> "$out/native/train.seconds"
    { time python "$scripts/predict_tum_spnet.py" \
        "$data" "$ckpt" "$ckpt/Large_300.pth" "$out/spnet" \
        > "$out/spnet.log" 2>&1; } 2> "$out/spnet.seconds"
)
test -s "$checkpoint"

source "$root/FastGS/runtime.sh"
export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"

score() {
    { time python "$scripts/score_tum_rgbd.py" "$data" "$2" "$out/$1" \
        > "$out/$1/test.log" 2>&1; } 2> "$out/$1/test.seconds"
}

refine_and_score() {
    local variant=$1 target=$out/$1
    { time python "$scripts/refine_tum_instant_depth.py" "$data" "$checkpoint" "$target" "$variant" \
        --completion "$out/spnet" > "$target/train.log" 2>&1; } 2> "$target/train.seconds"
    score "$variant" "$target/refined.ply"
}

score native "$checkpoint"
for variant in rgb observed full; do
    mkdir "$out/$variant"
    { time refine_and_score "$variant"; } 2> "$out/$variant/total.seconds"
done

python "$scripts/audit_tum_depth.py" "$data" "$out/depth" --export-depth \
    "native=$checkpoint" "rgb=$out/rgb/refined.ply" \
    "observed=$out/observed/refined.ply" "full=$out/full/refined.ply"
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/fixed-mask" "$data/results/E275/inputs" \
    "native=$out/depth/depth/native" "rgb=$out/depth/depth/rgb" \
    "observed=$out/depth/depth/observed" "full=$out/depth/depth/full"
