#!/usr/bin/env bash
grouping_root=${GAUSSIAN_GROUPING_ROOT:-$HOME/remotecode-bit/GaussianGrouping}
source "$HOME/remotecode-bit/InstantGS-repro/activate.sh" || return 1
export PYTHONPATH="$grouping_root/python:$HOME/remotecode-bit/FastGS/python:$HOME/remotecode-bit/InfiniSplat-v2/python:$HOME/remotecode-bit/FasterGS/python"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=${MAX_JOBS:-4}
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CPATH="$HOME/remotecode-bit/FasterGS/headers:$CUDA_INC_PATH:${CPATH:-}"
cd "$grouping_root/source"
