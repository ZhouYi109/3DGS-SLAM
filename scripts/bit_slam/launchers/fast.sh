#!/usr/bin/env bash
# Run from a clean SSH shell. Do not mix ROS 1 and ROS 2 overlays.
set -eo pipefail
root=${BIT_ROOT:-$HOME/remotecode-bit}
deps=$root/slam-deploy
mode=fast
bag=$(realpath -e "${1:-$root/datasets/park-short.bag}")
mkdir -p "$root/FAST-LIVO2/runs"
out=$(mktemp -d "$root/FAST-LIVO2/runs/$mode-XXXXXXXX")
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
