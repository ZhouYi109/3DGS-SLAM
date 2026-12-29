#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
root=${BIT_ROOT:-$HOME/remotecode-bit}
stage=$root/FAST-LIVO2/runs/${1:?isolated run name}
deps=$root/slam-deploy/E036
frontend=$root/FAST-LIVO2
reference=$frontend/runs/E060
[[ -f $stage/source/IMU_Processing.cpp ]]
src=$frontend/src
include=$deps/usr/include
library=$deps/usr/lib/x86_64-linux-gnu
mkdir -p "$stage"/{lib,deps,ray,ros,Log/result,Log/pcd,Log/image}
for archive in "$deps"/debs/{python3-*,rosout_*,rospack-tools_*,ros-environment_*,libgdal30_*,libopenni0_*}.deb; do
    [[ ! -f $archive ]] || dpkg-deb -x "$archive" "$stage/deps"
done
flags=(-std=c++17 -fPIC -O3 -DNDEBUG -march=native -fopenmp -DMP_EN -DMP_PROC_NUM=4
       -DROSCONSOLE_BACKEND_LOG4CXX -DROS_BUILD_SHARED_LIBS=1 '-DROS_PACKAGE_NAME="fast_livo"'
       -DX86_ARCH "-DROOT_DIR=\"$stage/\""
       -I"$include" -I"$include/xmlrpcpp" -I"$include/eigen3" -I"$include/pcl-1.12"
       -I"$include/opencv4" -I"$include/ni" -I"$include/openni2" -I"$src/vikit_common/include"
       -I"$src/vikit_ros/include" -I"$root/slam-deploy/Sophus" -I"$src/FAST-LIVO2/include")
g++ "${flags[@]}" -shared -Wl,-soname,libimu_proc.so -o "$stage/lib/libimu_proc.so" \
    "$stage/source/IMU_Processing.cpp" > "$stage/imu-build.log" 2>&1 &
imu=$!
g++ "${flags[@]}" -shared -Wl,-soname,liblaser_mapping.so -o "$stage/lib/liblaser_mapping.so" \
    "$src/FAST-LIVO2/src/LIVMapper.cpp" > "$stage/mapper-build.log" 2>&1 &
mapping=$!
wait "$imu"
wait "$mapping"

export ROS_IP=127.0.0.1 ROS_LOG_DIR="$stage/ros" QT_QPA_PLATFORM=offscreen
export ROS_HOME="$stage/ros"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export ROS_PACKAGE_PATH="$src:$deps/usr/share:$stage/deps/usr/share"
export CMAKE_PREFIX_PATH="$stage:$frontend/devel:$deps/usr"
export FAST_LIVO2_DESKEWED_RAY_DIRECTORY="$stage/ray"
export PYTHONPATH="$stage/deps/usr/lib/python3/dist-packages:$deps/usr/lib/python3/dist-packages"
python=/usr/bin/python3
tools=$stage/deps/usr/bin
export PATH="$tools:$PATH"
for name in libimage_transport_plugins.so librosbag_default_encryption_plugins.so; do
    test -s "$library/ros/$name"
    ln -sfn "$library/ros/$name" "$stage/lib/$name"
done
port=$("$python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export ROS_MASTER_URI="http://127.0.0.1:$port"
master= node=
cleanup() {
    if [[ -n $node ]] && kill -0 "$node" 2>/dev/null; then
        kill -INT "$node" || true
        for _ in $(seq 1 30); do
            kill -0 "$node" 2>/dev/null || break
            sleep .1
        done
    fi
    for pid in "$node" "$master"; do
        if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" || true
            wait "$pid" || true
        fi
    done
}
trap cleanup EXIT

"$python" "$tools/rosmaster" --core -p "$port" > "$stage/master.log" 2>&1 &
master=$!
"$python" - <<'PY'
import os, time
from xmlrpc.client import ServerProxy
api = ServerProxy(os.environ["ROS_MASTER_URI"])
for _ in range(100):
    try:
        if api.getPid("/native_rays")[0] == 1:
            break
    except OSError:
        time.sleep(.1)
else:
    raise SystemExit("ROS master did not start")
PY
"$python" "$tools/rosparam" load "$reference/params.yaml"
"$python" "$tools/rosparam" load "$reference/camera.yaml" /laserMapping

libs="$stage/lib:$frontend/devel/lib:$stage/deps/usr/lib:$stage/deps/usr/lib/x86_64-linux-gnu"
libs="$libs:$deps/usr/lib:$library:$library/ros:$library/blas:$library/lapack:$deps/lib/x86_64-linux-gnu:$root/slam-deploy/sophbuild"
LD_LIBRARY_PATH="$libs" "$frontend/devel/lib/fast_livo/fastlivo_mapping" > "$stage/frontend.log" 2>&1 &
node=$!
for _ in $(seq 1 40); do
    kill -0 "$node" || exit 1
    if "$python" "$tools/rosnode" ping -c 1 /laserMapping > "$stage/preflight.log" 2>&1; then
        break
    fi
    sleep .25
done
"$python" "$tools/rosnode" ping -c 1 /laserMapping >> "$stage/preflight.log" 2>&1
LD_LIBRARY_PATH="$libs" "$stage/deps/usr/lib/rosbag/play" --queue 512 --delay .3 \
    --rate "${MID360_REPLAY_RATE:-0.85}" "$root/datasets/mid360/mid360-outdoor-1.bag" > "$stage/play.log" 2>&1
sleep 2
kill -0 "$node"
cleanup
node= master=
test -s "$stage/Log/pcd/lidar_poses.txt"
test -n "$(find "$stage/ray" -maxdepth 1 -name '*.rays' -print -quit)"
