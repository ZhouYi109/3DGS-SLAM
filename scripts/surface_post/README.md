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

## Fixed-budget surface compression with training LiDAR

Use the same environment above. Use fresh experiment IDs when rerunning. All 331 training views and their scans are separate from the 992 evaluation views and their scans. The SLAM trajectory is shared, so the geometry checks estimate sensor consistency. They have been inspected during development.

```bash
# Cached inputs. Skip both if running only the --cold commands.
python project.py
python evidence.py E136
python run_cover.py E126 150000
python run_cover.py E127 150000 --visual
python run_cover.py E128 150000 --mode mean
python run_cover.py E130 150000 --weight .85
python run_cover.py E131 150000 --weight .85 --disk
opts="--weight .85 --disk --patch .18"
python run_cover.py E132 150000 $opts
python run_cover.py E133 60000 $opts
python run_cover.py E137 150000 $opts --epsilon .025
python run_cover.py E138 60000 $opts --epsilon .025
python run_cover.py E140 150000 $opts --epsilon .025 --grid
python run_cover.py E141 150000 $opts --epsilon .015 --grid
python run_cover.py E142 60000 $opts --epsilon .015 --grid
full="--cold --weight 1.55 --disk --patch .18 --epsilon .015 --grid"
python run_cover.py E145 150000 $full
python run_cover.py E146 60000 $full
balanced="--cold --weight .85 --disk --patch .18 --epsilon .025 --grid"
python run_cover.py E149 150000 $balanced
python run_cover.py E150 60000 $balanced
python cover_audit.py E129 E126 E127 E128
python cover_audit.py E135 E130 E131 E132 E133 E137 E138
python plane_audit.py E139 E126 E127 E128 E130 E131 E132 E133 E137 E138
python plane_audit.py E143 E140 E141 E142
python cover_audit.py E144 E140 E141 E142
python plane_audit.py E147 E145 E146
python cover_audit.py E148 E145 E146
python plane_audit.py E151 E149 E150
python cover_audit.py E152 E149 E150
```

The input adapter projects the E069 map using the source memberships and calibrated training cameras. The solver consumes aligned colour, expected camera depth and alpha, photos, poses and intrinsics, plus optional metric training returns. It resamples observations into a new RGB splat map. It cannot compress an arbitrary PLY without the adapter. The visual control omits new LiDAR input but retains the original calibration. Cached runs originally using E125 can read the same depths in E136, which adds point positions. The cold option rebuilds both inputs in RAM. Timing starts after imports and CUDA initialization. build_s covers fusion, quantization and refinement. from_input_s adds input preparation. wall_s includes map export and evaluation through metrics computation, excluding separate audits. The starting map, SLAM and E086 probes are pre-existing.

The camera hit raster stores projected returns. Missing evidence leaves the source depth unchanged. Reprojection cannot establish per-beam free space. The solver estimates a front layer, samples weighted sites and reassigns them among nearby representatives with a tangent-plane distance penalty. Refinement uses RGB, opacity coverage and the second moment of log depth about each evidence depth. The optional block SSIM is a training surrogate. The original evaluator measures SSIM. No class, edge label or spatial quota enters training.

For resolved sensor planes the fitted centre and the 3-sigma normal radius share one tolerance in metres. The grid estimator uses the largest resolved cell from 0.12 to 0.96 m. This local bound applies only to the supporting infinite plane. It provides no finite-boundary or global Hausdorff guarantee. Other disks can rotate. Inspect details.anchored and the independent plane probes before interpreting depth gains.

plane_audit.py samples 100,000 held-out camera-visible-frustum returns before z-buffering and fits 32-neighbour planes. It checks the nearest centre with opacity over 0.1. extent_mm is the median absolute normal offset plus three projected standard deviations, evaluated jointly per probe. within50 requires both centre distance below 100 mm and normal extent below 50 mm. These tests do not establish uniformity along physical creases. Both audit scripts require the archived E119 and E120 controls.

From the monorepo root, run `python scripts/surface_post/audit_cover.py ../remotecode-bit/SurfacePost` on the downloaded CSV and JSON archive to verify frame identities, means, and depth counts against E072 and write cover.csv.
