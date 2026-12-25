#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
deps=$(dirname "$root")/slam-deploy
bag=$(realpath -e "${1:-$root/../datasets/mid360/mid360.db3}")
source /opt/ros/humble/setup.bash
export LD_LIBRARY_PATH="$deps/pango/lib:$deps/trt/lib:$deps/libtorch/lib:/usr/local/cuda/lib64:$root/build/thirdparty/livox_ros_driver:$root/build:$LD_LIBRARY_PATH"
export ROS_LOCALHOST_ONLY=1 OMP_NUM_THREADS=4
mkdir -p "$root/runs"
out=$(mktemp -d "$root/runs/mid360-XXXXXXXX")
echo "$out"
cd "$out"
"$root/bin/mid360_frontend" "$bag" "$here/params.yaml" "$out/imu.tum" >frontend.log 2>&1
wc -l imu.tum
