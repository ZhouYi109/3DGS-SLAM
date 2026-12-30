#!/usr/bin/env bash
set -eo pipefail

root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
scripts=${TUM_INSTANT_SCRIPTS:-$root/slam-deploy/mid360_gs}
instant=$root/InstantGS-repro
stage=$1
out=$2
completion_or_mode=$3
comparison=${4:-}
fused_seed=$data/results/E281/repeat/surface/seed
variants=(rgb observed full)
if [[ $completion_or_mode == --compare-seeds ]]; then
    variants=(fused_observed measured_observed)
    archived=$data/results/E283/repeat/observed/point_cloud/iteration_1000/point_cloud.ply
    test -s "$archived"
elif [[ $comparison == --four-way ]]; then
    variants=(measured_observed observed full weak_completion)
    measured_seed=$data/results/E284/measured-seed
    test -s "$measured_seed/surface.npz"
    test -s "$completion_or_mode/summary.json"
fi
TIMEFORMAT='%R'
export PYTHONUNBUFFERED=1
mkdir "$out"

(
    source "$root/FastGS/runtime.sh"
    export PYTHONPATH="$instant/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
    export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
    { time python -c 'from gsplat.cuda._backend import _C; assert _C is not None' \
        > "$out/gsplat-warmup.log" 2>&1; } 2> "$out/gsplat-warmup.seconds"
    if [[ $completion_or_mode == --compare-seeds ]]; then
        { time python "$scripts/prepare_tum_surface_seed.py" "$data" "$out/measured-seed" \
            > "$out/seed.log" 2>&1; } 2> "$out/seed.seconds"
    fi
)

train_variant() (
    variant=$1
    target=$out/$variant
    seed=$fused_seed
    if [[ $variant == measured_observed ]]; then
        seed=${measured_seed:-$out/measured-seed}
    fi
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
    if [[ $variant == full || $variant == weak_completion ]]; then
        depth_args+=(--completion "$completion_or_mode")
    fi
    if [[ $variant == weak_completion ]]; then
        depth_args+=(--completion-weight 0.05)
    fi
    if [[ ${INSTANTGS_TRACE_DENSITY:-0} == 1 ]]; then
        export INSTANTGS_DENSITY_TRACE="$target/density.csv"
        printf '%s\n' 'step,event,before,clones,split_children,replaced_parents,structure_pruned,optimizer_pruned,opacity_scale_pruned,removed,after' > "$INSTANTGS_DENSITY_TRACE"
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
if [[ $completion_or_mode == --compare-seeds ]]; then
    models+=("e283_observed=$archived")
    audit+=("e283_observed=$out/depth/depth/e283_observed")
fi
for variant in "${variants[@]}"; do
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
