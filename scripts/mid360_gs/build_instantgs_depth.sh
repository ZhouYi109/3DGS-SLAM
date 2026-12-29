#!/usr/bin/env bash
set -eo pipefail

root=$HOME/remotecode-bit
instant=$root/InstantGS-repro
scripts=$root/slam-deploy/mid360_gs
stage=$1
source "$instant/activate.sh"
if [[ ! -d $stage ]]; then
    mkdir "$stage"
    cp -a arguments instantgs lpipsPyTorch scene utils train.py "$stage/"
    cd "$stage"
    sed -n 's|^+++ b/||p' "$scripts/instantgs_depth_gradient.patch" | while IFS= read -r path; do
        sed -i 's/\r$//' "$path"
    done
    git apply "$scripts/instantgs_depth_gradient.patch"
else
    cd "$stage"
    git apply --reverse --check "$scripts/instantgs_depth_gradient.patch"
fi
if [[ ${2:-} == --trace-density ]]; then
    trace_patch=$scripts/instantgs_density_trace.patch
    if ! git apply --reverse --check "$trace_patch" 2>/dev/null; then
        sed -i 's/\r$//' instantgs/training/densification/densification.cpp
        git apply "$trace_patch"
    fi
fi

export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=${MAX_JOBS:-2}
python - build_ext --inplace <<'PY'
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

package = Path("instantgs")
excluded = {package / "interface" / name for name in ("context.cpp", "image_loader.cpp")}
sources = sorted(
    (str(path) for path in package.rglob("*")
     if path.suffix in {".cpp", ".cu"} and path not in excluded),
    key=lambda path: (path.endswith(".cpp"), path),
)
host_flags = ["-O3", "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
              "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__", "-ffp-contract=off"]
setup(name="instantgs_depth_training", cmdclass={"build_ext": BuildExtension}, ext_modules=[
    CUDAExtension("_instantgs", sources, include_dirs=[str(package.resolve())],
                  extra_compile_args={"cxx": host_flags, "nvcc": ["-O3"]}),
])
PY
