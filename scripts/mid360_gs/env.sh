r=$HOME/remotecode-bit
d=$r/slam-deploy
a=$d/E036
e=$r/InstantGS-repro/env
g=$e/x86_64-conda-linux-gnu/sysroot/lib64
l=$a/usr/lib/x86_64-linux-gnu
lm=$r/lightning-lm/build/src/core/gs3d
lic=$r/Gaussian-LIC2/official
libs=$g:$e/lib:$l:$a/lib/x86_64-linux-gnu:$d/trt/lib:$d/libtorch/lib:$e/targets/x86_64-linux/lib:$lm:$d/sophbuild:$d/ros2/usr/lib/x86_64-linux-gnu
loader=$g/ld-linux-x86-64.so.2
libs=$a/lib/x86_64-linux-gnu:$libs:$a/usr/lib
loader=$a/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2
inc=$a/usr/include
cc=$e/bin/x86_64-conda-linux-gnu-g++
export PATH=$e/bin:$PATH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
data=$r/datasets/mid360/E036
dir=$d/mid360_gs
libs=$libs:$a/usr/lib/x86_64-linux-gnu/blas:$a/usr/lib/x86_64-linux-gnu/lapack
libs=$d/libtorch/lib:$libs
export ROS_PACKAGE_PATH=$lic/src
cd "$dir"
