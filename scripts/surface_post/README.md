# Held-out depth references for surface postprocessing

E086 measures existing metric maps on the 992 E057 test poses. It performs no optimization. Copy bench.py into the sibling SurfacePost project on the user-opened Naga instance. Keep the E057 cameras, E068 and E069 world maps, E069 memberships, original MID360 metadata, E034 trajectory and E060 deskewed scans in place.

```bash
base="$HOME/remotecode-bit"
root="$base/InfiniSplat-v2"
source "$base/InstantGS-repro/activate.sh"
export PYTHONPATH="$root:$root/python:$root/upstream/InfiniSplat_v2/src:$root/da3/src:$base/InstantGS-repro/src"
export TORCH_EXTENSIONS_DIR="$root/torch_extensions" TORCH_CUDA_ARCH_LIST=8.9
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$base/SurfacePost"
python bench.py
```

The script writes runs/E086/geometry.json, the LiDAR raster and three tensors of predicted depth, alpha and LiDAR depth. E072 selects contributing sources at the query pose. E069 and E068-global use all sources with conservative frustum culling. E068-global differs from the original nearest-submap E068 evaluation.

Report depth errors for coverage at alpha ≥ 0.85 alongside the fraction of all LiDAR returns covered and within 5% relative error. Camera and LiDAR share the SLAM trajectory, so this measures consistency. The timing excludes common scan preparation and final metric serialization. Do not tune on these held-out scans.
