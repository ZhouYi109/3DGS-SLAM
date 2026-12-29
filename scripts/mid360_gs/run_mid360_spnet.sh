#!/usr/bin/env bash
set -eo pipefail
root=$HOME/remotecode-bit
scripts=$root/slam-deploy/mid360_gs
here=$(cd "$(dirname "$0")" && pwd)
out=$root/Gaussian-LIC2/runs/${1:?experiment ID}
input=$out/input
baseline=$root/Gaussian-LIC2/runs/E038/config.yaml
spnet=$root/Gaussian-LIC2/official/src/Gaussian-LIC/ckpt

prepare() (
    source "$root/FastGS/runtime.sh"
    export PYTHONPATH="$root/datasets/mid360/full-python:$PYTHONPATH"
    python -u "$here/prepare_mid360_deskewed.py" "$root/datasets/mid360/E038" \
        "$root/FAST-LIVO2/runs" "$input"
)

train() (
    mode=$1
    result=$out/$mode
    if [[ $mode == on ]]; then
        source "$root/FastGS/runtime.sh"
        python -u "$here/predict_tum_spnet.py" "$input" "$spnet" "$spnet/Large_300.pth" "$result/spnet_depth"
        export LIC_SPNET_DEPTH_DIR="$result/spnet_depth"
    fi
    source "$scripts/env.sh"
    export MID360_SKIP_NATIVE_EVAL=1 GLOG_logtostderr=1
    cmp "$input/train.txt" "$input/native/frames.txt"
    "$loader" --inhibit-rpath '' --library-path "$libs" ./lic-spnet "$input/native" "$result/config.yaml" \
        "$result/map" "$lic/src/Gaussian-LIC/src/lpips"
    test -s "$result/map/point_cloud.ply"
)

score() (
    result=$out/$1
    source "$root/FastGS/runtime.sh"
    export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
    export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
    python -u "$here/score_mid360_lidar.py" render "$input" "$root/datasets/mid360/E038" \
        "$result/map/point_cloud.ply" "$result/test"
)

branch() {
    mode=$1
    result=$out/$mode
    mkdir "$result"
    if [[ $mode == on ]]; then
        sed 's/^depth_completion: false$/depth_completion: true/' "$baseline" > "$result/config.yaml"
    else
        cp "$baseline" "$result/config.yaml"
    fi
    mkdir "$result/map"
    { time train "$mode" > "$result/train.log" 2>&1; } 2>"$result/train.seconds"
    { time score "$mode" > "$result/test.log" 2>&1; } 2>"$result/test.seconds"
}

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
TIMEFORMAT='%3R'
mkdir "$out"
grep -qx 'depth_completion: false' "$baseline"
{ time prepare > "$out/prepare.log" 2>&1; } 2>"$out/prepare.seconds"
for setting in off on; do
    { time branch "$setting"; } 2>"$out/$setting.seconds"
done
diff -u "$out/off/config.yaml" "$out/on/config.yaml" > "$out/config.diff" || test "$?" -eq 1
(
    source "$root/FastGS/runtime.sh"
    python -u "$here/score_mid360_lidar.py" audit "$input" "$out"
) > "$out/audit.log" 2>&1
