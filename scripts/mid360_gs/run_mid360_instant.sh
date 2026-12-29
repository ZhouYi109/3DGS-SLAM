#!/usr/bin/env bash
set -eo pipefail
root=$HOME/remotecode-bit
here=$(cd "$(dirname "$0")" && pwd)
instant=$root/InstantGS-repro
stage=$instant/depth-training-e283
out=$instant/runs/${1:?experiment ID}
source_data=$root/Gaussian-LIC2/runs/E291/input
cameras=$root/datasets/mid360/E038
weights=$root/Gaussian-LIC2/official/src/Gaussian-LIC/ckpt
reuse=${2:-}
experiment=${3:-initialization}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
TIMEFORMAT='%3R'

runtime() {
    source "$root/FastGS/runtime.sh"
    export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
}

train() (
    source "$instant/activate.sh"
    cd "$stage"
    export PYTHONPATH="$stage:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/FasterGS/python"
    export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
    export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
    export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
    lib=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64
    depth_args=()
    if [[ $1 == c || $1 == d ]]; then
        depth_args=(--completion "$reuse/on/predictions")
        if [[ $1 == d ]]; then
            depth_args+=(--completion-weight 0.05)
        fi
    fi
    "$lib/ld-linux-x86-64.so.2" --library-path "$lib:$LD_LIBRARY_PATH" \
        "$CONDA_PREFIX/bin/python" -u "$here/train_instant_depth.py" \
        --training-depth "$out/data" --depth-report "$target/depth-training.json" "${depth_args[@]}" \
        --surface-init "$target/seed/surface.npz" --surface-report "$target/initial-shapes.json" \
        --res_downscales 2 --res_downscale_until_iter 600 \
        -s "$target/seed" -m "$target" --eval --quiet
)

branch() (
    target=$out/$1
    mkdir "$target"
    runtime
    args=()
    if [[ -n $reuse ]]; then
        seed_mode=$1
        if [[ $1 == c || $1 == d ]]; then
            seed_mode=on
        fi
        ln -s "$reuse/$seed_mode/seed" "$target/seed"
    elif [[ $1 == on ]]; then
        { time python "$here/predict_tum_spnet.py" "$out/data" "$weights" "$weights/Large_300.pth" \
            "$target/predictions" > "$target/predict.log" 2>&1; } 2> "$target/predict.seconds"
        args=(--predictions "$target/predictions")
    fi
    if [[ -z $reuse ]]; then
        { time python "$here/prepare_mid360_instant.py" "$out/data" --seed "$target/seed" "${args[@]}" \
            > "$target/seed.log" 2>&1; } 2> "$target/seed.seconds"
    fi
    { time train "$1" > "$target/train.log" 2>&1; } 2> "$target/train.seconds"
    { time python "$here/score_mid360_lidar.py" render "$source_data" "$cameras" \
        "$target/point_cloud/iteration_1000/point_cloud.ply" "$target/test" \
        > "$target/test.log" 2>&1; } 2> "$target/test.seconds"
)

modes=(off on)
case "$experiment" in
    initialization) ;;
    supervision)
        test -s "$reuse/on/predictions/summary.json"
        modes=(c d)
        ;;
    *) exit 2 ;;
esac
mkdir "$out"
(
    runtime
    python -c 'from gsplat.cuda._backend import _C; assert _C is not None'
    if [[ -n $reuse ]]; then
        test -s "$reuse/summary.json"
        ln -s "$reuse/data" "$out/data"
    else
        { time python "$here/prepare_mid360_instant.py" "$out/data" --build "$source_data" "$cameras" \
            > "$out/build.log" 2>&1; } 2> "$out/build.seconds"
    fi
)
for mode in "${modes[@]}"; do
    { time branch "$mode"; } 2> "$out/$mode.seconds"
done
if [[ $experiment == initialization ]]; then
    runtime
    python "$here/score_mid360_lidar.py" audit "$source_data" "$out" > "$out/audit.log" 2>&1
    python "$here/audit_mid360_instant.py" "$source_data" "$out" > "$out/regions.log" 2>&1
fi
