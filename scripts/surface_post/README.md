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

## Archived E087–E124 diagnostics

These experiments test the limits of heuristic sheet fitting and crease placement. There is no implementation of the proposed bidirectional surface covering solver here. Use a fresh working directory under the same parent, in the environment above with the E086 outputs under runs/E086. The scripts reuse fixed output names.

```bash
python project.py
python trial.py E110 hinge 150000 1100 photo --balance
python trial.py E111 flat 150000 1100 photo --balance
python trial.py E112 voxel 150000 1100 photo --balance
python trial.py E119 linked 150000 1100 photo --soft
python trial.py E120 linked 60000 1100 photo --soft
python trial.py E121 linked 150000 1100 teacher --soft
python edge_audit.py repeat_edges E110 E111 E112 E119 E120 E121
python synthetic.py
python synthetic.py --new
python synthetic.py --new --check
python long_edges.py
python long_edges.py --link
python long_edges.py --holdout
python long_edges.py --verified
```

- E087 projects the existing map to training rays using source membership and the original keyframe poses. This resampling pipeline cannot use a bare PLY as its only input. The photo target uses the original training images. The teacher target uses the source colours. Both use source depths.
- E088–E092 omit the additional visibility guard. E093–E097 use a hard guard, E099–E103 use soft scoring. E106–E109 check normal dispersion and test log depth moments. E110–E114 separate flat interiors from verified creases. E119–E121 add a shared line lattice. The trial summaries exclude E087 preparation. The output map.pt stores xyz, wxyz quaternion, scale, opacity and RGB, with fitted and locked flags. Render all rows globally without source selection.
- E098, E104 and E105 test controlled point sets with supplied noisy normals. E116–E118 and E124 check longer edges across cell boundaries. E123 was an intermediate run before the witness test changed. Its archived results use the earlier code. The current verified option reproduces the E124 protocol. CUDA reductions may change assignments.
- E115 and E122 measure depth discontinuities. A pair consists of two returns within six pixels whose depth gap exceeds 0.4 m and 20% of the nearer depth. Both must have alpha at least 0.85 and relative depth error below 10% to count as correct. This measures occlusion discontinuities, not physical crease labels.
