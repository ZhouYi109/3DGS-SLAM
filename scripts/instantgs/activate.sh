# Source from bash. IGROOT may point to a different offline deployment.
export IGROOT="${IGROOT:-$HOME/remotecode-bit/InstantGS-repro}"
export MAMBA_ROOT_PREFIX="$IGROOT/mamba"
eval "$("$IGROOT/bin/micromamba" shell hook -s bash)"
micromamba activate "$IGROOT/env" || return 1
export TORCH_HOME="$IGROOT/torch"
export PYTHONNOUSERSITE=1 PIP_NO_INDEX=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_HOME="$CONDA_PREFIX"
export CUDA_INC_PATH="$CONDA_PREFIX/targets/x86_64-linux/include"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
cd "$IGROOT/src" || return 1
