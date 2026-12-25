#!/usr/bin/env bash
# Run from a clean SSH shell. Do not mix ROS 1 and ROS 2 overlays.
set -eo pipefail
root=${BIT_ROOT:-$HOME/remotecode-bit}
deps=$root/slam-deploy
mode=lic2
if [[ ${1:-} == --local ]]; then mode=lic2-local; shift; fi
bag=$(realpath -e "${1:-$root/datasets/park-short.bag}")
mkdir -p "$root/Gaussian-LIC2/runs"
out=$(mktemp -d "$root/Gaussian-LIC2/runs/$mode-XXXXXXXX")
echo "Output: $out"
export ROS_LOG_DIR="$out/ros"
mkdir -p "$ROS_LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$deps/sophbuild:$deps/libtorch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export ROS_MASTER_URI=http://127.0.0.1:$port ROS_IP=127.0.0.1 QT_QPA_PLATFORM=offscreen
cleanup() {
    for pid in "${node:-}" "${master:-}"; do
        if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
            kill -INT "$pid" || true
            wait "$pid" || true
        fi
    done
}
trap cleanup EXIT
cd "$root/Gaussian-LIC2"
backend=official
if [[ $mode == lic2-local ]]; then backend=gs; fi
source coco/devel/setup.bash
source "$backend/devel/setup.bash" --extend
export ROS_PACKAGE_PATH="$ROS_PACKAGE_PATH:/usr/share"
roscore -p "$port" >"$out/core.log" 2>&1 &
master=$!
sleep 3
w=$PWD/$backend/src/Gaussian-LIC
mkdir "$out/map"
stdbuf -oL "$backend/devel/lib/gaussian_lic/gs_mapping" _config_path:="$w/config/r3live.yaml" \
    _result_path:="$out/map" _lpips_path:="$w/src/lpips" >"$out/gs.log" 2>&1 &
node=$!
sleep 5
rosnode ping -c 1 /gaussianlic
c=$PWD/coco/src/Coco-LIC
coco/devel/lib/cocolic/odometry_node _project_path:="$c" \
    _config_path:="$c/config/ct_odometry_r3live.yaml" _bag_path:="$bag" >"$out/coco.log" 2>&1
for ((i=0; i<${GS_SAVE_TIMEOUT:-300}; ++i)); do
    grep -q 'Gaussian-LIC Done' "$out/gs.log" && break
    kill -0 "$node" 2>/dev/null || break
    sleep 1
done
grep -q 'Gaussian-LIC Done' "$out/gs.log"
test -s "$out/map/point_cloud.ply"
head -c 1024 "$out/map/point_cloud.ply" | strings | grep 'element vertex'
