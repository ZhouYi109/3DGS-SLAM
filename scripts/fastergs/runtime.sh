#!/usr/bin/env bash
faster_root=${FASTERGS_ROOT:-$HOME/remotecode-bit/FasterGS}
source "$HOME/remotecode-bit/InstantGS-repro/activate.sh" || return 1
export PYTHONPATH="$faster_root/cuda:$faster_root/python:$faster_root/nerficg-main/src:$HOME/remotecode-bit/FastGS/python:$HOME/remotecode-bit/InfiniSplat-v2/python"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=${MAX_JOBS:-5}
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CPATH="$faster_root/headers:$CUDA_INC_PATH:${CPATH:-}"
cd "$faster_root/nerficg-main"
