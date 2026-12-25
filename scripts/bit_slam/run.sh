#!/usr/bin/env bash
# Run from a clean SSH shell. Do not mix ROS 1 and ROS 2 overlays.
set -eo pipefail
root=${BIT_ROOT:-$HOME/remotecode-bit}
deps=$root/slam-deploy
case ${1:-} in
  lightning) default=$root/datasets/park-short.db3 ;;
  fast|lic2|lic2-local) default=$root/datasets/park-short.bag ;;
  *) echo "Usage: bash run.sh {lightning|fast|lic2|lic2-local} [bag] [Lightning YAML]" >&2; exit 2 ;;
esac
mode=$1
bag=$(realpath -e "${2:-$default}")
mkdir -p "$root/runs"
out=$(mktemp -d "$root/runs/$mode-XXXXXXXX")
echo "Output: $out"
export ROS_LOG_DIR="$out/ros"
mkdir -p "$ROS_LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$deps/sophbuild:$deps/libtorch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
if [[ $mode == lightning ]]; then
    cfg=$(realpath -e "${3:-$root/lightning-lm/config/bit_r3live_smoke.yaml}")
    source /opt/ros/humble/setup.bash
    cd "$root/lightning-lm"
    export LD_LIBRARY_PATH="$deps/trt/lib:$deps/pango/lib:$PWD/build/thirdparty/livox_ros_driver:$PWD/build:$LD_LIBRARY_PATH"
    export ROS_LOCALHOST_ONLY=1
    bin/run_slam_offline --input_bag "$bag" --config "$cfg" --map_path "$out/map" 2>&1 | tee "$out/lightning.log"
    test -s "$out/map/global.pcd"
    exit 0
fi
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
if [[ $mode == fast ]]; then
    cd "$root/FAST-LIVO2"
    source devel/setup.bash
    export ROS_PACKAGE_PATH="$ROS_PACKAGE_PATH:/usr/share"
    mkdir -p src/FAST-LIVO2/Log/{result,image,pcd}
    roslaunch -p "$port" fast_livo mapping_r3live_hku.launch rviz:=false >"$out/fast.log" 2>&1 &
    node=$!
    sleep 5
    rosnode ping -c 1 /laserMapping
    rosbag play -r 0.65 "$bag" >"$out/play.log" 2>&1
    sleep 3
    rosnode ping -c 1 /laserMapping
    cleanup
    node=
    cp src/FAST-LIVO2/Log/result/r3live_hku*.txt "$out/"
    test -s "$out/r3live_hku.txt"
    exit 0
fi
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
