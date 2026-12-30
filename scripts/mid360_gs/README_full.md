# E038 · MID360 全量四路 3DGS

在用户开启的 Naga 内复跑。数据源为 E034 的两条固定轨迹和原始 `mid360-outdoor-1.bag`。读取 bag 中全部 RGB 帧与雷达点，以相机曝光补偿后的时间与两条轨迹做交集。保留原始帧号，按共同时间顺序每八帧保留一张测试图。train.txt 和 test.txt 定义正式划分。

```bash
root=$HOME/remotecode-bit
data=$root/datasets/mid360
scripts=$root/slam-deploy/mid360_gs
source "$root/InstantGS-repro/activate.sh"
python -m pip install --no-index --no-deps --target "$data/full-python" "$data"/full-wheels/*.whl
PYTHONPATH="$data/full-python" python "$scripts/extract_full.py" "$data" "$data/E038-raw"
PYTHONPATH="$data/full-python" python "$scripts/prepare.py" "$root" "$data/E038-raw" "$data/E038"
bash "$scripts/build.sh" lic
for backend in instant fastgs lm lic; do
    bash "$scripts/full_run.sh" "$backend"
done
```

本地准备 Python 3.11 Linux 离线 wheel 后上传到 full-wheels，包含 rosbags、lz4、zstandard、ruamel.yaml 和 scipy。FastGS、InstantGS 与两套 C++ 后端复用前次部署。

原生后端只读训练帧的逐帧图像、深度和点云，不把测试帧送入建图。Lightning-LM 与 Gaussian-LIC2 输出标准 3DGS PLY 后，用 FastGS 的光栅化器和各自固定轨迹的测试相机渲染。InstantGS 与 FastGS 自行按同样的每八帧留一规则训练和渲染。四者都逐张核对保存的测试 GT 与 test.txt 指定原图，再用同一函数计算 PNG 的 PSNR。

## E291 · MID360 Gaussian-LIC2 with and without SPNet

Use the fixed E038 1,157/166 frame lists, RGB images and FAST-LIVO2 optical poses. `prepare_mid360_deskewed.py` reads the native body-frame scans from FAST-LIVO2 E060, checks scan timestamps against the E034 original FAST-LIVO2 track and E038 metadata, transforms the points to the same FAST-LIVO2 world, and retains the nearest measured return at each calibrated image pixel from 1 to 40 m. It puts only training scans in the native mapper packets and serializes held-out measured rays separately. Both runs use the E273 `lic-spnet` executable and E038's native mapping configuration. SPNet runs on the training RGB and its measured depth prompt. For the 400-pixel height, pad to 416 at the bottom and crop the prediction back, preserving all original input coordinates. The official gate, edge filter, and depth limit for added points stay in effect. Both arms supervise depth with the measured samples.

Stage these four E291 scripts in one directory on the existing Naga. Reuse the E273 runtime and weights. Make the existing RGB-D PLY reader importable next to the scorer.

```bash
root=$HOME/remotecode-bit
scripts=$root/slam-deploy/mid360_gs
stage=$scripts/E291
ln -s "$scripts/score_tum_rgbd.py" "$stage/score_tum_rgbd.py"
bash "$stage/run_mid360_spnet.sh" E291
```

The test stage renders RGB and gsplat expected camera-axis depth at the same held-out cameras. It keeps measured rays separately from predicted depth and opacity. The paired audit computes depth MAE/RMSE on exactly the same measured samples covered by both maps, with alpha at least 0.5 and a finite positive depth, and reports each map's own measured-ray coverage and the size of the intersection. It also reports depth bands and alpha 0.85 as a sensitivity check. The test scores compare projected sensor observations conditioned on the fixed camera trajectory. Each branch wall clock begins before configuration and ends after testing, and the on branch includes SPNet inference and writes. Shared input preparation and the paired audit are separately timed.

## E292 · Diagnose MID360 SPNet ray occlusion

Use the frozen E291 maps and test-ray arrays. Stage `diagnose_mid360_spnet.py` and `diagnose_tum_ray_layers.py` together with the existing `score_tum_rgbd.py` import in a fresh directory. Load the same FastGS runtime, gsplat path and extensions as in the E291 test stage.

```bash
root=$HOME/remotecode-bit
runs=$root/Gaussian-LIC2/runs
python -u "$root/slam-deploy/mid360_gs/E292/diagnose_mid360_spnet.py" \
    "$runs/E291" "$root/datasets/mid360/E038" "$runs/E292"
```

The main counterfactual reuses the CUDA rasterizer on the existing tile intersections, with zero alpha for all projected Gaussian centers at camera-axis depth below 20 m. The original full rendering is verified against the archived E291 rays and the same low-level rasterizer. A separate contribution trace reports approximate individual weights and also supports a return-relative cut for rays whose reconstructed full depth matches the renderer within 5 mm. The additive squared-error attribution compares the full-ray depth change with the far-only depth change on rays having far-only alpha at least 0.1 in both maps. The saved PLYs do not provide individual Gaussian lineage. `summary.json` gives the five largest frame-level squared-error increases and the all-ray check. `rays.csv` and `examples.json` preserve shared ray depths, optical layer statistics, and dropped coverage rays.

## E293 · MID360 InstantGS initialization with measured depth supervision

Use the E283 CUDA build, E291 deskewed packets and SPNet weights on the existing Naga.
Stage the following files together in `$HOME/remotecode-bit/slam-deploy/mid360_gs/E293`.

- `prepare_mid360_instant.py`, `prepare_tum_surface_seed.py`, `predict_tum_spnet.py`
- `train_instant_depth.py`, `train_instant_surface.py`, `run_mid360_instant.sh`
- `score_mid360_lidar.py`, `score_tum_rgbd.py`, `audit_mid360_instant.py`
- `compare_mid360_instant.py` for paired repeats

```bash
cd "$HOME/remotecode-bit/slam-deploy/mid360_gs/E293"
bash run_mid360_instant.sh E293-2x
```

Choose a fresh run name for each repeat. The input builder aliases E038's FAST-LIVO2
`images_fast.bin` as the training camera file and takes the first training return per 5 cm voxel.
Both arms retain the measured seeds. The on arm also runs SPNet on training frames and adds
one predicted sample per empty voxel from an 8-pixel grid with at least one adjacent training
frame agreeing within 2.5 cm plus 1% of depth. Both arms use 1–40 m, local PCA initialization,
the same measured-only Smooth L1 depth callback and the same native RGB training schedule.
The default 160×100 stage hit the packed contributor limit with the larger cloud. Start both
at 320×200, then switch to 640×400 at step 600. Keep the default 1,000-iteration setting.

Run directories under `InstantGS-repro/runs` contain separate seed, prediction, training,
test and branch wall times. The branch wall clock includes seed generation and any prediction.
Shared packet conversion, warm-up and paired diagnostics are separate.
`regions.json` uses the projected held-out ray center and measured depth to count distinct
training scans within 10 cm. Low support means at or below the first quartile within each
of 1–5, 5–10, 10–20 and 20–40 m, including ties. A pair of returns within 12 pixels
with a depth gap exceeding both 1 m and 15% of the nearer range flags a possible occlusion.
Separate near and far sides, excluding ambiguous layers from the side-specific masks.
Repeat at 8 and 16 pixels for sensitivity. Differences are on minus off, with descriptive
95% intervals from 2,000 paired circular block resamples of eight held-out frames each.

The optional second argument reuses both initialization clouds from the primary run. The
resulting repeat wall times exclude seed preparation. The comparison script identifies
the frame with the largest absolute contribution to the primary paired MAE difference
and reports its influence separately, keeping all frames in the main evaluation.

```bash
runs=$HOME/remotecode-bit/InstantGS-repro/runs
for i in 2 3; do
    bash run_mid360_instant.sh E293-repeat-$i "$runs/E293-2x"
done
python compare_mid360_instant.py "$runs/E293-2x" "$runs/E293-repeat-2" "$runs/E293-repeat-3"
```

## E295 · MID360 InstantGS completed depth supervision

Stage the updated training entry point, runner and `compare_mid360_supervision.py`
alongside the other E293 scripts. Reuse E293's training-only predictions and the same
fused seed for both new runs. C pools measured and predicted valid pixels in a single
Smooth L1 mean weighted by 0.25. D uses two separate means, weighted by 0.25 for measured
and 0.05 for predicted. A measured target takes precedence at each resolution in both runs.

```bash
runs=$HOME/remotecode-bit/InstantGS-repro/runs
for id in E295 E295-repeat-2 E295-repeat-3; do
    bash run_mid360_instant.sh "$id" "$runs/E293-2x" supervision
done
python compare_mid360_supervision.py \
    --baselines "$runs/E293-2x" "$runs/E293-repeat-2" "$runs/E293-repeat-3" \
    --experiments "$runs/E295" "$runs/E295-repeat-2" "$runs/E295-repeat-3"
```

The comparison checks camera metadata, training sample counts and held-out ray order.
It uses the intersection of all twelve maps at alpha 0.5, the E293 sensor-defined regions,
and per-map coverage measured before intersection. E295 wall time excludes cached seed
generation and cached SPNet inference. The first E293 A and B runs include their corresponding
preparation. All repeats exclude shared conversion and paired scoring.

## E296 · MID360 LiDAR and camera visibility agreement

Place `audit_mid360_visibility.py`, `summarize_mid360_visibility.py`,
`prepare_mid360_deskewed.py` and `score_mid360_lidar.py` together on Naga.
Use the E291 depth packets, the E038 fixed poses, and the E060 scans. The
full-python directory provides SciPy and the YAML reader.

```bash
root=$HOME/remotecode-bit
scripts=$root/slam-deploy/mid360_gs/E293
source "$root/FastGS/runtime.sh"
export PYTHONPATH="$root/datasets/mid360/full-python:$PYTHONPATH"
python "$scripts/audit_mid360_visibility.py" "$root/datasets/mid360/E038" \
    "$root/Gaussian-LIC2/runs/E291/input" "$root/FAST-LIVO2/runs" "$root/datasets/mid360/E296"
cd "$root/InstantGS-repro/runs"
python "$scripts/summarize_mid360_visibility.py" "$root/datasets/mid360/E296" \
    --score-radius 12 \
    --baselines E293-2x E293-repeat-2 E293-repeat-3 \
    --experiments E295 E295-repeat-2 E295-repeat-3
```

Use two training scans before and two after each held-out scan, within 0.35 seconds.
Each pair produces a separate triangulation using only measured endpoints. Retain
triangles with all vertices near the query at 2, 4, 6, 8, 12, 16 or 24 pixels and reject large depth
spans. Supported means both surfaces are within the same depth tolerance of the
return. Possible occlusion means both estimates agree on a nearer surface. Other
cases remain unknown. No held-out scan provides a triangle. The LiDAR centers
at the two reference poses and their midpoint are origin sensitivity checks.
The E060 PCD export lacks point timestamps, so these centers do not recover the
per-return emission origin. This is a projection audit with the existing scan
reconstruction and camera poses. It does not establish first-return or optical
visibility ground truth.

## E297 · MID360 firing origins and frozen-map ray scoring

Stage the local `FAST-LIVO2/src/IMU_Processing.cpp` and the four E297 scripts
listed below in an unused Naga run's `source/` directory. The replay compiles
two shared libraries against the installed FAST-LIVO2 and archived E036 ROS
dependencies. It uses the E060 camera and mapper parameters and a private
ROS master. It does not replace the existing libraries or logs.

```bash
root=$HOME/remotecode-bit
stage=$root/FAST-LIVO2/runs/E297-replay
scripts=$stage/source
bash "$scripts/run_mid360_native_rays.sh" E297-replay
g++ -std=c++17 -O3 -fopenmp -shared -fPIC \
    "$scripts/render_native_ray_reference.cpp" -o "$stage/lib/native-ray-reference.so"

source "$root/FastGS/runtime.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$root/datasets/mid360/full-python:$root/slam-deploy/mid360_gs/E291:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
python "$scripts/validate_mid360_native_rays.py" "$root" "$stage" "$stage/verified"
models=$root/InstantGS-repro/runs/E293-2x
python "$scripts/score_mid360_native_rays.py" "$stage/verified" "$stage/lib/native-ray-reference.so" \
    "$models/off/point_cloud/iteration_1000/point_cloud.ply" \
    "$models/on/point_cloud/iteration_1000/point_cloud.ply" "$stage/score.json"
```

Each binary sidecar stores the scan times and one row per deskew-loop input
return. A row contains the firing-time offset, raw endpoint, scan-end IMU
endpoint, and corresponding firing origin. Validation requires a bag match
on time and raw coordinates, a matching replay PCD row, and preservation of
the original lidar range. The scan's first return may be compensated more
than once by the original backward loop. Exclude that row even when its
range passes validation. Keep the original poses for both frozen maps.
Select at most one reference return per camera pixel, then cast the ray
from the firing origin to the measured endpoint in world coordinates.

The CPU reference renderer orders the truncated Gaussian peaks along each
ray. Its alpha is a compositing proxy. The depth at an alpha threshold
and the expected range share the same alpha coverage for each threshold.
Report early, in-window, late, and missing on a fixed ray set and MAE and
RMSE where both maps are covered. The selected tolerance windows are a
sensitivity analysis and have no sensor-probability calibration.

## E298 · Fixed-count MID360 ray-window pilot

On Naga, stage the E298 training and scoring scripts, the E297 validator,
native reference renderer and native score helper in
`FAST-LIVO2/runs/E298/source`. Use the same E297 replay sidecars, the E293
measured-only model and the E291 input. Preserve E293's regional masks for
the camera depth audit.

```bash
root=$HOME/remotecode-bit
stage=$root/FAST-LIVO2/runs/E298
scripts=$stage/source
cameras=$root/datasets/mid360/E038
packets=$root/Gaussian-LIC2/runs/E291/input
e293=$root/InstantGS-repro/runs/E293-2x
checkpoint=$e293/off/point_cloud/iteration_1000/point_cloud.ply
source "$root/FastGS/runtime.sh"
export PYTHONPATH="$scripts:$root/slam-deploy/mid360_gs/E293:$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$root/datasets/mid360/full-python:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"

g++ -O3 -std=c++17 -fopenmp -shared -fPIC \
    "$scripts/render_native_ray_reference.cpp" -o "$stage/rays.so"
python "$scripts/validate_mid360_native_rays.py" "$root" \
    "$root/FAST-LIVO2/runs/E297-replay" "$stage/verified" --save-train
python "$scripts/train_mid360_ray_window.py" "$cameras" "$packets" \
    "$stage/verified" "$checkpoint" "$stage/rays.so" "$stage/pilot"
python "$scripts/score_mid360_ray_window.py" "$cameras" "$packets" \
    "$stage/verified" "$checkpoint" "$stage/rays.so" "$stage/pilot" \
    "$e293/regions.npz" "$stage/assessment"
```

All arms update the centers, principal scales and opacity logits for a
single pass of 1,157 training images. Rotation, SH appearance, camera poses,
and Gaussian count are fixed. The base loss is RGB L1 plus observed
camera-depth Smooth L1. The free-space arm adds the optical thickness
integrated before the return window on the native LiDAR ray. The window
arm also penalizes the absence of mass within that window. Each ray term
has coefficient 0.02. The half-width is the greater of 5 cm and 1% of
range. This is a fixed tolerance sensitivity point, without lidar
likelihood calibration.

The candidate boxes conservatively enclose each allowed training ellipsoid
and are reused across arms. Differentiable integration is truncated at
five sigma. The camera metric uses the frozen E291 projection and masks.
Native depth uses the E297 range renderer. The integrated prefix and
window masses are separate model diagnostics. Compare MAE/RMSE on the
four-map common support and bootstrap temporally paired differences using
eight-frame blocks. The pilot starts from a trained map and measures
refinement time. Preparation and both evaluation runtimes are separate.

## E299 · Exact batch prefix protection on fixed proposals

The E298 free-space branch provides the reference and the E298 window branch
provides the alternate parameters. Stage `select_mid360_ray_edits.py` with the
updated E298 Python scripts and native reference source. Recompile the
shared library to include the reusable candidate tree. Use the root,
runtime, camera paths, E293 directory, and exports shown above.

```bash
reference=$root/FAST-LIVO2/runs/E298
stage=$root/FAST-LIVO2/runs/E299
scripts=$stage/source
export PYTHONPATH="$scripts:$PYTHONPATH"
g++ -O3 -std=c++17 -fopenmp -shared -fPIC \
    "$scripts/render_native_ray_reference.cpp" -o "$stage/rays.so"
python "$scripts/select_mid360_ray_edits.py" "$packets" "$reference/verified" \
    "$reference/pilot/free/map.ply" "$reference/pilot/window/map.ply" \
    "$stage/rays.so" "$stage/edit"
python "$scripts/score_mid360_ray_window.py" "$cameras" "$packets" \
    "$reference/verified" "$reference/pilot/free/map.ply" "$stage/rays.so" "$reference/pilot" \
    "$e293/regions.npz" "$stage/assessment" --manifest "$stage/edit/manifest.json"
```

Sort reference centers by Morton code and group them into packets of 16.
Each proposal substitutes all center, scale and opacity values in its
packet. Select proposals against 128 verified rays per frame. Reserve every
fourth 40-frame block of the training sequence for a separate diagnostic.
Protect reference rays that reach the measured window with prefix
transmittance above one half and conditional window mass at least one
half. The maximum additional prefix thickness on each such ray is 0.02.
Both values are fixed proxy thresholds.

The candidate index covers the union of both maps' Gaussian bounds. The
prefix and window thickness differences are additive across groups. The
positive-envelope branch bounds every subset of its selected groups. The
signed branch checks only the final indivisible batch and permits signed
compensation. Both progressively remove proposals responsible for excess
on protected rays. Ranking controls use the same candidate source and edit
counts. Report protection on both selection rays and excluded training
blocks, then run the independent E298 camera and native ray evaluations
on the original holdout. The block diagnostic shares the earlier maps'
training history. The prefix guarantee applies only to the measured
selection rays and the chosen optical-thickness proxy.

## E300 · Repair proposals using hit and free-space evidence

Stage the E300 proposal generator, E299 selector, and E298 training and
scoring helpers. Use the same runtime, camera paths and packet preparation
as above. The E299 reusable-tree library and the E298 PLYs can be reused.

```bash
stage=$root/FAST-LIVO2/runs/E300
scripts=$stage/source
e298=$root/FAST-LIVO2/runs/E298
e299=$root/FAST-LIVO2/runs/E299
export PYTHONPATH="$scripts:$PYTHONPATH"
python "$scripts/generate_mid360_ray_edits.py" "$packets" "$e298/verified" \
    "$e298/pilot/free/map.ply" "$e298/pilot/window/map.ply" \
    "$e299/edit-reuse/joint.ply" "$e299/edit-reuse/accepted.npz" \
    "$e299/rays-reuse.so" "$stage/edit"
python "$scripts/score_mid360_ray_window.py" "$cameras" "$packets" \
    "$e298/verified" "$e298/pilot/free/map.ply" "$e299/rays-reuse.so" "$e298/pilot" \
    "$e293/regions.npz" "$stage/assessment" --manifest "$stage/edit/manifest.json"
```

Use E299's ranking group identities and training ray split. Each group
picks its strongest excess prefix on a protected training ray and its
greatest isolated hit benefit on a training ray. Subtract the component
of the prefix gradient parallel to the hit-window gradient before each
repair step. When the two gradients leave no useful tangent, use the
prefix gradient alone. Keep the final displacement within the original
proposal's normalized group norm. Run three relinearizations and an exact
prefix check with backtracking. Revert a group if the line search fails.

Compare the raw direction, per-group uniform shrinking, and the repaired
direction on exactly the same nonzero groups. Match the normalized step
norm of the two adjusted versions group by group. The manifest also
includes the free-space map, the full hit-window map, and E299's signed
batch selection with its original edit budget. Report witness feasibility,
cross-ray transfer, and RGB and geometric holdout metrics separately.
A selected witness passing the optical-thickness proxy check does not protect
every other ray that intersects the same group.

## E301 · True two-to-one merging on LiDAR-supported surfaces

Stage `merge_mid360_surfaces.py` with the E298 camera and native score
helpers. Use the same E298 ray directory and free-space PLY, and the
reusable candidate tree from E299. The local scoring mask is frozen by
the merged pairs, independently of the candidate variant.

```bash
stage=$root/FAST-LIVO2/runs/E301
scripts=$stage/source
e298=$root/FAST-LIVO2/runs/E298
e299=$root/FAST-LIVO2/runs/E299
export PYTHONPATH="$scripts:$PYTHONPATH"
python "$scripts/merge_mid360_surfaces.py" "$packets" "$e298/verified" \
    "$e298/pilot/free/map.ply" "$e299/rays-reuse.so" "$stage/edit"
python "$scripts/score_mid360_ray_window.py" "$cameras" "$packets" \
    "$e298/verified" "$e298/pilot/free/map.ply" "$e299/rays-reuse.so" "$e298/pilot" \
    "$e293/regions.npz" "$stage/assessment" --manifest "$stage/edit/manifest.json" \
    --merge-support "$stage/edit/merge_support.npz"
```

Alternate 12-frame training blocks between planes fitted from unthinned
verified returns. Geometric agreement requires support in both folds
from multiple scans, plane alignment, small plane separation and
overlapping donors. Freeze disjoint pairs and require the pair's
old hit-window contribution on at least two sampled rays in each fold.
Record separate per-donor observability. The camera and native tests
remain on the original 166 holdout frames.

Compare weaker donor deletion, three-dimensional moment matching, an
anchor-based planar refit, and planar projection of the matched moments.
The latter is the starting point for the ray-footprint fit. Fit the new
Gaussian's measured hit and prefix optical thickness against the sum of
both donors. Keep the center on the fitted plane, with bounded tangent
center and shape updates. Compare opacity-only and joint tangent/opacity
updates. The balanced variant gives equal weight within a pair to rays
with an original window contribution and other rays in the broad phase.
Determine both strata from the unedited pair. The normal thickness uses
both folds' plane residuals. Fit the remaining parameters on fold A.
Fold B contributes to pair eligibility and is reused for transfer
diagnostics. Report whole-map scores
and scores on held-out returns within 12 cm of a pair center. Camera
appearance stays fixed during fitting, with identical blended SH for
all merged replacements.

## E302 · Camera-visible contributions of fixed merges

Use the FastGS runtime and source paths for E301 and the existing
MID360 evaluators. Reuse the output of the full E301 merge run.

```bash
stage=$root/FAST-LIVO2/runs/E302
e301=$root/FAST-LIVO2/runs/E301
e298=$root/FAST-LIVO2/runs/E298
e299=$root/FAST-LIVO2/runs/E299
a=$e301/edit-full
base=$e298/pilot/free/map.ply
export PYTHONPATH="$stage/source:$e301/source:$PYTHONPATH"
python "$stage/source/fit_mid360_visible_merges.py" "$base" "$a/projected.ply" \
    "$a/moment.ply" "$a/merge_support.npz" "$a/merge.json" "$packets" "$cameras" "$stage/edit"
python "$e301/source/score_mid360_ray_window.py" "$cameras" "$packets" "$e298/verified" \
    "$base" "$e299/rays-reuse.so" "$e298/pilot" "$e293/regions.npz" "$stage/assessment-full" \
    --manifest "$stage/edit/manifest.json" --merge-support "$a/merge_support.npz"
```

Compare RGB-only distillation from the input map and the same RGB loss
plus composited visibility matching. A binary feature marks the donors
or replacements, with all other splats still participating in occlusion.
Both arms optimize the same six bounded parameters per replacement.
Normal displacement, normal thickness, SH, donor membership, and
all unedited splats stay fixed. Fit on 117 views from fold A at the
native camera resolution. Check projected RGB and visibility matching
on 116 views from fold B and use the 166 untouched test poses for
measured surface depth and image quality. Fold B participated in the
earlier selection of donors.

## E303 · Separate center correction from normal shape changes

Reuse the same E301 donors, merged SH and opacity. The covariance
comparison uses the measured normal of the planar model as the common
reference. Separately project the center, rescale covariance along
the normal, or zero the tangent-normal covariance terms while holding
normal variance fixed. The center-and-alignment variant preserves this
normal variance too. Use the same 166 held-out frames for all arms.

```bash
stage=$root/FAST-LIVO2/runs/E303
e301=$root/FAST-LIVO2/runs/E301
e298=$root/FAST-LIVO2/runs/E298
e299=$root/FAST-LIVO2/runs/E299
a=$e301/edit-full
base=$e298/pilot/free/map.ply
export PYTHONPATH="$stage/source:$e301/source:$PYTHONPATH"
python "$stage/source/ablate_mid360_surface_projection.py" "$base" "$a/moment.ply" \
    "$a/projected.ply" "$a/merge_support.npz" "$stage/edit"
python "$stage/source/score_mid360_ray_window.py" "$cameras" "$packets" "$e298/verified" \
    "$base" "$e299/rays-reuse.so" "$e298/pilot" "$e293/regions.npz" "$stage/assessment-full" \
    --manifest "$stage/edit/manifest.json" --merge-support "$a/merge_support.npz"
```

## E304 · Match displacement across visibility and geometry controls

Reuse the E301 full merge run and the E303 center-only map. This stage
moves replacement centers along one prescribed LiDAR normal direction
per pair. A fold-A plane bounds the movement. Two probe positions and
two randomized backward passes at each camera approximate the diagonal
of the rendered RGB and unedited-coverage Jacobian Gram matrix. Use 117
fold-A views. Check full rendered differences on 116 fold-B views and
score the unchanged 166-frame held-out split.

```bash
stage=$root/FAST-LIVO2/runs/E304
e301=$root/FAST-LIVO2/runs/E301
e298=$root/FAST-LIVO2/runs/E298
e299=$root/FAST-LIVO2/runs/E299
a=$e301/edit-full
center=$root/FAST-LIVO2/runs/E303/edit/center.ply
base=$e298/pilot/free/map.ply
export PYTHONPATH="$stage/source:$root/FAST-LIVO2/runs/E302/source:$e301/source:$PYTHONPATH"
python "$stage/source/select_mid360_normal_steps.py" "$base" "$a/moment.ply" "$a/projected.ply" \
    "$center" "$a/merge_support.npz" "$a/merge.json" "$packets" "$cameras" "$e298/verified" "$stage/edit"
python "$stage/source/score_mid360_ray_window.py" "$cameras" "$packets" "$e298/verified" \
    "$base" "$e299/rays-reuse.so" "$e298/pilot" "$e293/regions.npz" "$stage/assessment-full" \
    --manifest "$stage/edit/manifest.json" --merge-support "$a/merge_support.npz"
```

The geometry-only and sensitivity-aware arms solve a separable quadratic
with the same total center displacement. Two shuffled controls preserve
the adaptive arm's exact distances in meters and only exchange steps
within comparable geometry strata and movement bounds. Output
`steps.npz` retains the prescribed bounds, per-pair risk, distance, and
steps. The diagonal risk omits cross-edit terms and derivatives of
visibility order changes. Use it for ranking and report the exact
composited transfer audit alongside holdout results.

## E305–E306 · Native LiDAR range and matched optical loss

Use the E301/E302 support code, compiled native ray library and the same
FastGS runtime. E305 adds directional native range derivatives to the
reference renderer. It checks derivatives by two-sided finite
differences through the original ordered native renderer before fitting.
The direction and opacity derivatives retain the full scene context.
The sparse robust range solve can be run with and without the E304
optical term.

```bash
e301=$root/FAST-LIVO2/runs/E301
e298=$root/FAST-LIVO2/runs/E298
e304=$root/FAST-LIVO2/runs/E304
e305=$root/FAST-LIVO2/runs/E305
e306=$root/FAST-LIVO2/runs/E306
a=$e301/edit-full
base=$e298/pilot/free/map.ply
lib=$e305/ray-jacobian.so
export PYTHONPATH="$e306/source:$e305/source:$root/FAST-LIVO2/runs/E302/source:$e301/source:$PYTHONPATH"
g++ -std=c++17 -O3 -fPIC -fopenmp -shared \
    "$e305/source/render_native_ray_reference.cpp" -o "$lib"
python "$e306/source/fit_mid360_ray_normal_steps.py" "$e304/edit" "$a/projected.ply" \
    "$a/merge_support.npz" "$a/merge.json" "$packets" "$e298/verified" "$lib" "$e305/edit-full" \
    --cameras "$cameras"
python "$e306/source/fit_mid360_ray_normal_steps.py" "$e304/edit" "$a/projected.ply" \
    "$a/merge_support.npz" "$a/merge.json" "$packets" "$e298/verified" "$lib" "$e306/edit-full" \
    --e305 "$e305/edit-full" --cameras "$cameras"
for stage in "$e305" "$e306"; do
    python "$e306/source/score_mid360_ray_window.py" "$cameras" "$packets" "$e298/verified" \
        "$base" "$lib" "$e298/pilot" "$e293/regions.npz" "$stage/assessment-full" \
        --manifest "$stage/edit-full/manifest.json" --merge-support "$a/merge_support.npz"
done
```

Use fold A to build the sparse directional derivatives, fold B to
compare predictions to exact native replays, and the original 166 frames
for frozen holdout evaluation. Both stages preserve the selected pairs,
centers' allowed movement ranges and total physical displacement from
E304. E306 also uses the E304 optical-risk value as its ceiling. It
searches the Lagrange multiplier and saves the best feasible iterate,
including a pre-existing feasible solution from E304. This ceiling
is a matched diagnostic on the diagonal optical proxy. Evaluate
actual rendered differences separately.
