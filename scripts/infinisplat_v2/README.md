# InfiniSplat v2 · MID360 E040

## E272 · TUM RGB-D depth comparison

Use the [E226 TUM split](../mid360_gs/README_tum_rgbd.md) and its 72 held-out images. Select every fourth frame from the 499 training images. Reconstruct four-view submaps with one shared anchor between consecutive windows, with the final window aligned to the end of the sequence. Assign each test frame to the submap whose mean anchor timestamp is closest. The model uses the supplied TUM camera poses and intrinsics with zero refinement. Training and test depth stay out of the model and out of the metric scale conversion. The conversion uses the provided and effective anchor camera baselines.

Render at the original TUM resolution with the same gsplat expected-depth and accumulated-alpha threshold as E271. `covered` reports a method's own predicted pixels and `common` reports the same pixels across every supplied map. Report `coverage` alongside both errors, and use `all_with_penalty` only to compare with the older 5 m fallback score. The Gaussian count sums all independent submaps. `wall_s` includes setup and the comparative rendering, which is also recorded separately in `comparison_s`.

```bash
root=$HOME/remotecode-bit
infini=$root/InfiniSplat-v2
data=$root/datasets/tum/E226
source "$root/InstantGS-repro/activate.sh"
export PYTHONPATH="$infini/python:$infini/upstream/InfiniSplat_v2/src:$infini/da3/src:$root/InstantGS-repro/src:$root/slam-deploy/mid360_gs"
export TORCH_EXTENSIONS_DIR="$infini/torch_extensions"
export HF_HUB_OFFLINE=1
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
python -u "$infini/eval_tum.py" "$data" "$infini/weights" "$infini/runs/E272-repeat" \
    "lm=$root/lightning-lm/runs/E226-repeat/map/point_cloud.ply" \
    "lic=$root/Gaussian-LIC2/runs/E226/map/point_cloud.ply" \
    "instant=$root/InstantGS-repro/runs/E226-final/point_cloud/iteration_1000/point_cloud.ply" \
    "fastgs=$root/FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply"
```

## E278 · Shared DA3 geometry and Gaussian depth on TUM

Use the E272 runtime above and the frozen E272 submap assignment JSON. On Naga the current `eval_tum.py` is staged under `slam-deploy/infinisplat_v2`. Include `$infini` in `PYTHONPATH` so it can reuse `run.py`.

```bash
data=$root/datasets/tum/E226
old=$data/results/E275
out=$data/results/E278
scripts=$root/slam-deploy
export PYTHONPATH="$PYTHONPATH:$infini"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir "$out"
time python "$scripts/infinisplat_v2/eval_tum.py" "$data" "$infini/weights" "$out/depth" \
    --paired-depth "$infini/runs/E272/submaps.json"
python "$scripts/mid360_gs/compare_tum_depth_completion.py" audit "$data" "$out/comparison" "$old/inputs" \
    "projection=$old/projection" "spnet=$old/spnet" "mapanything=$old/mapanything" \
    "lidar_vggt_correspondence=$data/results/E276/predictions/correspondence" \
    "vggt=$data/results/E277/vggt" "da3=$data/results/E277/da3" \
    "infinisplat=$out/depth/infinisplat" "da3_raw=$out/depth/da3_raw" "da3_raw_2px=$out/depth/da3_raw_2px"
python "$scripts/mid360_gs/compare_tum_depth_completion.py" audit "$data" "$out/paired" "$old/inputs" \
    "infinisplat=$out/depth/infinisplat" "da3_raw=$out/depth/da3_raw"
python "$scripts/mid360_gs/compare_tum_depth_completion.py" audit "$data" "$out/paired-2px" "$old/inputs" \
    "infinisplat=$out/depth/infinisplat" "da3_raw_2px=$out/depth/da3_raw_2px"
```

The pinned release returns the back-projected points from its own DA3 ViT-Giant branch before voxel merging and attribute filtering. Project these points into the same held-out camera used by the Gaussian renderer, in the same local coordinate frame and with the same metric scale. Keep the closest positive depth per pixel; an additional readout fills gaps up to two pixels using the shared nearest-neighbor rule. Its inputs exclude the held-out RGB and Kinect measurements. The Gaussian readout uses expected depth at accumulated alpha at least 0.5. The scorer excludes the frozen Kinect prompt pixels from E275 for every method. Pairwise audit summaries compare identical supported pixels.

Each paired timing charges the shared full submap forward pass, including Gaussian decoding, and adds the indicated readout time. The direct point readout does not separately measure the DA3-only model inference. The global shell wall time includes all heads, readouts, and in-process RGB and E272 depth scoring.

## MID360 deployment and evaluation

Run on the existing Naga RTX 4090. The deployment root is
`~/remotecode-bit/InfiniSplat-v2`. The runner uses the CUDA/PyTorch runtime and
VGG LPIPS assets from the InstantGS deployment, with InfiniSplat dependencies in
its own `python/` directory.

- InfiniSplat source: [8e8c2f33b7b2e01a77d47e73a8900bb9c86a9488](https://github.com/zju3dv/InfiniSplat/tree/8e8c2f33b7b2e01a77d47e73a8900bb9c86a9488/InfiniSplat_v2),
  under `upstream/InfiniSplat_v2/src`.
- Depth Anything 3: [41736238f5bced4debf3f2a12375d2466874866d](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/41736238f5bced4debf3f2a12375d2466874866d),
  under `da3/src`.
- Base bundle: [b74fe1fa44059e420f09614d3b3d50e4334470af](https://huggingface.co/Edisoneh/InfiniSplat-v2/tree/b74fe1fa44059e420f09614d3b3d50e4334470af).
  Place `config.json` and `model.safetensors` under `weights/`.

```bash
root="$HOME/remotecode-bit/InfiniSplat-v2"
data="$HOME/remotecode-bit/datasets/mid360/E038"
for mode in fast self; do
  bash "$root/run.sh" "$mode" "$data" "$root/weights" "$root/runs/E040/$mode"
done
```

The input is the 1,323 consecutive images with FAST-LIVO2 coverage in E038.
Zero-based indices 0, 4, 8, … are keyframes. The 331 unique keyframes give 83
four-view submaps, with the preceding group's last keyframe repeated in the
final submap. Each of the remaining 992 frames is assigned to the submap whose
four keyframe indices have the nearest mean, with ties going to the earlier
submap. All submaps are reconstructed independently with zero refinement steps.

The FAST-LIVO2 arm converts the supplied trajectory into each submap's effective
camera coordinates. The self-estimated arm reconstructs with the official DA3
pose prepass. For evaluation only, it estimates test camera pose and intrinsics
in batches with the four submap keyframes as anchors and maps those poses into
the existing submap's camera coordinates. A degenerate anchor fit uses
interpolation within those four self-estimated poses and records the affected
frames. Test images never enter the Gaussian reconstruction. Evaluation uses the
official 518-pixel input preparation, gsplat and matching VGG LPIPS, SSIM and PSNR.

Each arm writes `protocol.json`, `summary.json`, `metrics.csv`, rendered PNGs,
and one NumPy Gaussian scene and test-camera archive per submap. Counts in the
summary are the sum across independent maps. Mapping time covers synchronized
four-view inference, test time includes test pose inference where applicable,
rendering, scoring and output, and the total wall includes model load and scene
serialization. Use a fresh output directory for a new wall-time benchmark.
Existing completed submaps are reused when resuming a run.

## E055 overlapping views

The DA3 four-view study keeps the original 331 keyframes and 992 test
images. Consecutive submaps share two keyframes, with a final end-aligned
window. Camera intrinsics for rendering are the elementwise median of the
four effective anchor matrices. DA3 estimates the test pose from the
anchors and test image batch. No test RGB enters scene reconstruction.

```bash
root="$HOME/remotecode-bit/InfiniSplat-v2"
data="$HOME/remotecode-bit/datasets/mid360/E038"
output="$root/runs/E055-repeat"
bash "$root/run.sh" self "$data" "$root/weights" "$output" \
    --near-plane 0.04 --median-k --overlap 2 --candidates
source "$HOME/remotecode-bit/InstantGS-repro/activate.sh"
python "$root/select_views.py" "$output" "$data"
```

Use `selected.json` for aggregate scores. The candidate CSV includes
repeat views of the same test frame. Each selector picks exactly one map
per frame, using only the time offset, local camera geometry, or a
combination of low-alpha area, geometry, extrapolation and pose fallback.
All methods share the same candidate generation and scoring wall time.
The optional comparison video requires the E042 saved scenes and E054
control scores, the InfiniSplat runtime and an FFmpeg executable.

```bash
export PYTHONPATH="$root/python:$root/upstream/InfiniSplat_v2/src:$root/da3/src"
export TORCH_EXTENSIONS_DIR="$root/torch_extensions"
python "$root/compare_overlap.py" "$output" "$data" \
    "$root/runs/E042/near-0.04" "$root/runs/E054/near-0.04-fixed.csv"
```

## Official demo on Naga

Download `examples-png.zip` from the pinned base bundle locally, then upload
it to the deployment root. The three commands below use the official CLI and
all supplied images at its default resolution.

```bash
root="$HOME/remotecode-bit/InfiniSplat-v2"
work="$root/runs/E041"
source "$HOME/remotecode-bit/InstantGS-repro/activate.sh"
export PYTHONPATH="$root/python:$root/upstream/InfiniSplat_v2/src:$root/da3/src"
python -m zipfile -e "$root/examples-png.zip" "$work/sample"
data="$work/sample/examples/data"
python -m infinisplat --model "$root/weights" --images-dir "$data/dtu_provided/images" \
  --cameras "$data/dtu_provided/cameras.npz" --output "$work/dtu_provided-518" --no-html
python -m infinisplat --model "$root/weights" --images-dir "$data/hypersim_da3_pose/images" \
  --pose-mode da3-pose --output "$work/hypersim_da3_pose-518" --no-html
python -m infinisplat --model "$root/weights" --images-dir "$data/hypersim_provided/images" \
  --cameras "$data/hypersim_provided/cameras.npz" --max-views 50 \
  --output "$work/hypersim_provided-518" --no-html
```

Use a fresh output directory for each CLI run. See the
[official examples](https://github.com/zju3dv/InfiniSplat/blob/8e8c2f33b7b2e01a77d47e73a8900bb9c86a9488/InfiniSplat_v2/examples/README.md)
for scene provenance and the standalone viewer option.

## E057–E059 · FAST-LIVO2 + InfiniSplat v2

Adapted the [Instant NuRec static ownership rule](https://github.com/NVIDIA/instant-nurec/blob/20a36788e437148951678f644e2fbc5ef70f35ae/instant_nurec/predict/primitive_merge.py) for calibrated pinhole images. Recover metric scale and rigid pose per chunk from the four input cameras. Keep the closest covering chunk and the runner-up within 5 m of the best distance. If all frusta miss a point, keep its source. Render the entire result at each FAST-LIVO2 test pose with the original near plane converted to meters. No sky, ISP or dynamic layers.

Optional E059 uses equal-weight covariance moment matching with activated opacity and SH DC averaging, targeting 1.8–2 M points. The saved world.pt is a CPU float32 tensor with columns xyz, quaternion wxyz, positive scales xyz, opacity and SH DC RGB. E058 merge.json records source counts before voxelization. check_world.py renders transformed chunks separately and checks PSNR against E057 on all held-out images.

```bash
root=~/remotecode-bit/InfiniSplat-v2
source ~/remotecode-bit/InstantGS-repro/activate.sh
cd "$root"
export PYTHONPATH="$root/python:$root/upstream/InfiniSplat_v2/src:$root/da3/src:$HOME/remotecode-bit/InstantGS-repro/src"
export TORCH_EXTENSIONS_DIR="$root/torch_extensions" TORCH_CUDA_ARCH_LIST=8.9
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
data=../datasets/mid360/E038
bash run.sh fast "$data" "$PWD/weights" runs/E057-repeat --near-plane 0.04 --views-per-map 4 --overlap 1 --median-k
python merge_fast.py "$data" runs/E057-repeat runs/E058-repeat
python voxel_fast.py "$data" runs/E057-repeat runs/E058-repeat runs/E059-repeat
python check_world.py "$data" runs/E057-repeat runs/E058-repeat
```

## E060–E067 · MID360 LiDAR alignment and visibility tests

Use FAST-LIVO2 body scans saved with pcd_save_en=true, type=1, interval=1 and colmap_output_en=false. Naga already has 1,323 binary PCDs at FAST-LIVO2/runs/E060/pcd, exported from feats_undistort in the IMU frame. Do not apply the LiDAR-to-IMU transform again. Use the original E034 IMU trajectory and E038 calibrated cameras at the same timestamps (+400 microseconds). The replay trajectory is only used to validate timestamp correspondence.

Run from InfiniSplat-v2 with the Python environment above and the original E057 data. Change the output paths when repeating.

```bash
data=../datasets/mid360/E038
tracks=../FAST-LIVO2/runs
python lidar_merge.py "$data" runs/E057 "$tracks" runs/E060
python carve_fast.py "$data" runs/E057 "$tracks" runs/E060 runs/E061
for pair in "E062 gate" "E063 soft" "E064 fullgate" "E065 rawsoft" "E066 hardsoft" "E067 nearest"; do
  set -- $pair
  python source_view.py "$data" runs/E057 runs/E060 "runs/$1" "$2"
done
python compare_lidar.py "$data" runs | ffmpeg -f rawvideo -pixel_format rgb24 -video_size 1036x708 -framerate 7.5 -i pipe:0 -an -vcodec libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart runs/E063/lidar.mp4
```

- E060 fits one median depth ratio per keyframe, then the median across four views. Scale centers about the mean camera position and scale Gaussian axes, keeping poses and clipping distances fixed. Compare held-out projections with alpha above 0.85 both times. Repeated keys use the same pixel split. Sample counts include repeats across chunks. Fit uses no held-out RGB views.
- E061 removes splats violating free space in two or more views with more conflicts than supporting views. E061 summary merge_s includes E060 processing. Read carve_s for incremental timing.
- E062 and E064 compare ownership filtering on/off with the same 4 m, 60 degree source-camera gate, always including the current block. E062 and E066 verify exact equality to the saved E060 tensor.
- E063 and E066 use the same temporal interpolation of optical thickness with ownership off/on. E065 omits depth calibration, E067 selects only the nearest calibrated block. Source-view timing includes rebuilding the map from cached E060 factors. E063 world.pt stores all calibrated blocks in source order with lengths in merge.json by_source. The temporal renderer needs the E057 ordering. Loading all splats together will not reproduce the temporal blend.

## E068–E073 · Local depth, surface association and visibility

Run on Naga from the InfiniSplat-v2 folder with the environment above. Use a new output path for each repeat. E063 provides the full globally scaled world coordinates in source order. No new model training is required.

```bash
data=../datasets/mid360/E038
python check_surface.py
python local_depth.py "$data" runs/E057 ../FAST-LIVO2/runs runs/E063 runs/E068
python surface_map.py "$data" runs/E057 runs/E068 runs/E069
python render_surface.py "$data" runs/E057 runs/E069 runs/E069 global
python render_surface.py "$data" runs/E057 runs/E069 runs/E070 blend
python render_surface.py "$data" runs/E057 runs/E069 runs/E071 visible
python render_surface.py "$data" runs/E057 runs/E069 runs/E072 pose
python render_surface.py "$data" runs/E057 runs/E068 runs/E073 unmerged
python compare_lidar.py "$data" runs --surface | ffmpeg -f rawvideo -pixel_format rgb24 -video_size 1036x708 -framerate 7.5 -i pipe:0 -an -vcodec libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart runs/E071/surface.mp4
```

E068 smooths robust LiDAR residuals on a bilateral grid indexed by image coordinates and log depth. Corrections are applied along rays from the block center and capped at 7%. The E060 holdout pixel split is reused. Depth errors are paired at pixels covered before and after each correction. E068 tests the nearest corrected block only.

E069 associates points within 3 cm cells. Each group contains at most one observation per source. Eligibility uses projected source depth, separation, color, sorted covariance scales and, for flat splats, the least-variance normal and point-to-plane offset. Merge moment estimates in the strongest contributor's axes. Unmatched points stay separate. The grouping is approximate and does not search neighboring cells. The global renderer culls spatial blocks conservatively without using source time.

Keep E069/world.pt, membership.pt, merge.json and the E057 protocol and cameras together. The int32 membership tensor maps original rows (split by by_source) to merged indices. The map keeps one physical copy per merged surface sample. E070 interpolates optical thickness between two temporal neighbors, counting shared rows once. E071 renders expected depth and alpha of the dominant block at the query pose, reduces secondary opacity at depth conflicts and increases it in holes. E072 chooses the pair by projecting the query pose onto keyframe trajectory segments. The benchmark still uses the original intrinsics and clipping distances. E073 uses E068 with no association and ordinary temporal interpolation.

For timing, E068 summary includes fitting and nearest rendering. E069 merge.json records the separate build and save. The summaries of render_surface.py report renderer setup in merge_s and the same value under setup_s in render_config.json. Their wall_s includes loading, setup, rendering, output and scoring. Add E069 build_wall_s once to include building the fused map. Only E071 and E072 make an extra depth pass at each blended query.

## E289 · MID360 self-estimated pose comparison

Use the E272 runtime above. On Naga, pass the E038 directory with rectified images and the original E035 registration timestamps. With the pinned InfiniSplat weights, infer four RGB views at a time with two overlap anchors. The E035 files select synchronized frame IDs. The inference receives images alone, using `da3-pose`, long side 518, zero refinement, and the same effective camera poses as the mapping runner. Save only the poses and the inference timing.

```bash
root=$HOME/remotecode-bit
infini=$root/InfiniSplat-v2
out=$infini/runs/E289
sfm=$root/COLMAP/E035
time python -u "$out/pose_mid360.py" "$root/datasets/mid360/E038" \
    "$sfm/frames.csv" "$sfm/global_poses/camera_m.tum" \
    "$infini/weights" "$out/exact_poses.json.zlib"
```

Copy the compressed pose data to the local mirror. The scorer needs E034 FAST-LIVO2 and Lightning-LM IMU trajectories, E035's metric COLMAP camera trajectory, and `datasets/mid360/calib.json`. It interpolates the SLAM trajectories to the calibrated RGB exposure times and compares optical camera poses. The E035 trajectory uses the same source exposure IDs and its original LiDAR-derived metric scale.

```powershell
$root = '../remotecode-bit'
$out = "$root/InfiniSplat-v2/runs/E289"
uv run --python 3.12 --with numpy --with scipy --with matplotlib python scripts/infinisplat_v2/compare_mid360_poses.py $root "$out/exact_poses.json.zlib" "$out/exact"
```

Local rotation compares adjacent camera pairs without reference alignment. Local translation direction uses the same pairs with FAST-LIVO2 motion at least 0.2 m. Overlapping windows yield repeated observations of some pairs. For the full trajectory, chain similarities through shared RGB anchors before using any reference. Compare tracks after full-sequence rigid alignment to FAST-LIVO2 for Lightning-LM and COLMAP and similarity alignment for InfiniSplat. A second InfiniSplat alignment fits the first 66 poses and scores the remaining 265. These are relative comparisons on a sequence with no external trajectory ground truth. `summary.json`, `local_pairs.csv`, `submap_links.csv`, the aligned TUM tracks, and `trajectories.png` record the results. The optional `--archived-protocol` uses the saved E055 matrices and linearly interpolates COLMAP centers with spherical interpolation of the rotations because the frame lists differ by one source index.

## E290 · Eight-view MID360 pose comparison

Use the same E289 inputs, weights, runtime and 331 synchronized RGB frames. Run `pose_mid360.py` twice with `--views 8 --overlap 2` and `--views 8 --overlap 4`. Use a separate output for each, and record the command wall time in seconds using Bash `TIMEFORMAT='%3R'`. Score each compressed pose file using the E289 command with `--four-view-dir` pointing to the existing E289 exact-frame comparison and `--inference-wall-log` pointing to its remote command wall time. These flags produce overlaid trajectories, matched two-anchor jump statistics where applicable, and comparable timing.

A low-baseline link has less than 0.20 m of FAST-LIVO2 displacement between its first and last shared anchor. A large jump uses a relative window scale outside [0.5, 2]. Counts across different window strides describe each configuration's own links. The two-overlap comparison additionally joins on both shared frame IDs. For the four-overlap run, the scorer also stitches the very same predictions using just the middle two shared poses and keeps the full-overlap low-baseline mask for that ablation. No depth or SLAM poses enter the InfiniSplat inference or stitching.
