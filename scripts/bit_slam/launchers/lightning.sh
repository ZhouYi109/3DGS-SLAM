#!/usr/bin/env bash
# Run from a clean SSH shell. Do not mix ROS 1 and ROS 2 overlays.
set -eo pipefail
root=${BIT_ROOT:-$HOME/remotecode-bit}
deps=$root/slam-deploy
mode=lightning
bag=$(realpath -e "${1:-$root/datasets/park-short.db3}")
mkdir -p "$root/lightning-lm/runs"
out=$(mktemp -d "$root/lightning-lm/runs/$mode-XXXXXXXX")
echo "Output: $out"
export ROS_LOG_DIR="$out/ros"
mkdir -p "$ROS_LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$deps/sophbuild:$deps/libtorch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
cfg=$(realpath -e "${2:-$root/lightning-lm/config/bit_r3live_smoke.yaml}")
source /opt/ros/humble/setup.bash
cd "$root/lightning-lm"
export LD_LIBRARY_PATH="$deps/trt/lib:$deps/pango/lib:$PWD/build/thirdparty/livox_ros_driver:$PWD/build:$LD_LIBRARY_PATH"
export ROS_LOCALHOST_ONLY=1
bin/run_slam_offline --input_bag "$bag" --config "$cfg" --map_path "$out/map" 2>&1 | tee "$out/lightning.log"
test -s "$out/map/global.pcd"
exit 0
