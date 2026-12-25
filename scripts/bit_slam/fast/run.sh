#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
bag=$(realpath -e "${1:-$root/../datasets/mid360/mid360-outdoor-1.bag}")
source "$root/devel/setup.bash"
export LD_LIBRARY_PATH="$root/../slam-deploy/sophbuild:$LD_LIBRARY_PATH"
export ROS_PACKAGE_PATH="$ROS_PACKAGE_PATH:/usr/share"
export ROS_IP=127.0.0.1 OMP_NUM_THREADS=4
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
export ROS_MASTER_URI=http://127.0.0.1:$port
mkdir -p "$root/runs" "$root/src/FAST-LIVO2/Log/result"
out=$(mktemp -d "$root/runs/mid360-XXXXXXXX")
echo "$out"
export ROS_LOG_DIR=$out/ros
mkdir "$ROS_LOG_DIR"
roslaunch -p "$port" "$here/mid360.launch" >"$out/frontend.log" 2>&1 &
pid=$!
trap 'kill -INT "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
sleep 4
rosnode ping -c 1 /laserMapping
rosbag play -r "${RATE:-1}" "$bag" >"$out/play.log" 2>&1
sleep 4
rosnode ping -c 1 /laserMapping
log="$root/src/FAST-LIVO2/Log/result/mid360_outdoor.txt"
test "$log" -nt "$out/play.log" || test "$log" -nt "$out/ros"
cp "$log" "$out/imu.tum"
wc -l "$out/imu.tum"
