#!/usr/bin/env bash
flash_root=${FLASHSPLAT_ROOT:-$HOME/remotecode-bit/FlashSplat}
source "$HOME/remotecode-bit/InstantGS-repro/activate.sh" || return 1
export PYTHONPATH="$flash_root/source:$flash_root/python:$HOME/remotecode-bit/GaussianGrouping/python:$HOME/remotecode-bit/FastGS/python:$HOME/remotecode-bit/InfiniSplat-v2/python"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=${MAX_JOBS:-4}
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CPATH="$HOME/remotecode-bit/FasterGS/headers:$CUDA_INC_PATH:${CPATH:-}"
cd "$flash_root/source"
