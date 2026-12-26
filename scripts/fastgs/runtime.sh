#!/usr/bin/env bash
fast_root=${FASTGS_ROOT:-$HOME/remotecode-bit/FastGS}
source "$HOME/remotecode-bit/InstantGS-repro/activate.sh" || return 1
export PYTHONPATH="$fast_root/python"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=${MAX_JOBS:-4}
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
cd "$fast_root/upstream"
