#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="${INFINISPLAT_ROOT:-$HOME/remotecode-bit/InfiniSplat-v2}"
instant="${IGROOT:-$HOME/remotecode-bit/InstantGS-repro}"
source "$instant/activate.sh"
export PYTHONPATH="$root/python:$root/upstream/InfiniSplat_v2/src:$root/da3/src:$instant/src"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS="${MAX_JOBS:-4}"
export TORCH_EXTENSIONS_DIR="$root/torch_extensions"
export HF_HUB_OFFLINE=1
exec python -u "$script_dir/run.py" "$@"
