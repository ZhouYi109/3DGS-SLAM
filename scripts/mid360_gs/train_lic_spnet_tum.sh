#!/usr/bin/env bash
set -eo pipefail
root=$HOME/remotecode-bit
scripts=$root/slam-deploy/mid360_gs
run=$1
tum=$2
baseline=$3
out=$root/Gaussian-LIC2/runs/$run
spnet=$root/Gaussian-LIC2/official/src/Gaussian-LIC/ckpt

test -s "$baseline"
grep -qx 'depth_completion: false' "$baseline"
cmp "$tum/train.txt" "$tum/native/frames.txt"
mkdir "$out"
mkdir "$out/map"
sed 's/^depth_completion: false$/depth_completion: true/' "$baseline" > "$out/config.yaml"

(
    source "$root/FastGS/runtime.sh"
    python -u "$scripts/predict_tum_spnet.py" "$tum" "$spnet" "$spnet/Large_300.pth" "$out/spnet_depth"
)

source "$scripts/env.sh"
export MID360_SKIP_NATIVE_EVAL=1 GLOG_logtostderr=1
export LIC_SPNET_DEPTH_DIR="$out/spnet_depth"
"$loader" --inhibit-rpath '' --library-path "$libs" ./lic-spnet "$tum/native" "$out/config.yaml" \
    "$out/map" "$lic/src/Gaussian-LIC/src/lpips"
test -s "$out/map/point_cloud.ply"
