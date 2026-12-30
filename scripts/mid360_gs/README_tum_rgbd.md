# E226 · Fixed-pose backend benchmark on TUM RGB-D

Download [Freiburg1 desk](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/) locally. Use its Kinect RGB and registered depth images with the motion-capture RGB camera trajectory. See the [official file format and calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).

```powershell
python scripts/mid360_gs/prepare_tum_rgbd.py <rgbd_dataset_freiburg1_desk> <output/E226>
```

The preparation tool pairs RGB and depth one-to-one within 20 ms and interpolates the motion-capture pose at the RGB timestamp. It holds out every eighth paired image, including index zero. The standard TUM unrectified pinhole calibration is used, with the principal point expressed in pixel-edge coordinates. Training depth maps are sampled on a rotating 10-pixel lattice and unprojected to world coordinates. Lightning-LM and Gaussian-LIC2 receive the training samples through the existing geometry packet bridge. InstantGS and FastGS use the same packet samples fused with 2.5 cm voxel sampling for seed initialization. The test depth files are isolated in `test_depth/` and opened only by the evaluator.

Upload the prepared data and these scripts from the local machine. Use the existing Naga deployment and previously built backends. For each run, use a fresh output identifier such as E226.

```bash
root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
scripts=$root/slam-deploy/mid360_gs
source "$root/FastGS/runtime.sh"
for method in lm lic instant fastgs; do
    out=$data/results/$method
    python "$scripts/measure_run.py" "$out" \
        "bash $scripts/train_tum_rgbd.sh $method E226 $data" \
        "bash $scripts/test_tum_rgbd.sh $method E226 $data $out"
done
```

The trainers use the existing backend configurations and each method's default iteration budget from the MID360 comparison. All output PLY files are rendered under one camera convention and one gsplat RGB and expected optical-axis depth evaluator. InstantGS's quantized spherical-harmonic coefficients are decoded by its native PLY loader. RGB metrics are image means. Depth MAE and RMSE weight each valid Kinect pixel equally across the held-out sequence. Depth is valid between 0.4 and 5 m inclusive. A prediction with accumulated alpha below 0.5 or without a finite positive depth uses a 5 m fallback for the error calculation. Also report the fraction of sensor-valid pixels with a covered predicted depth. Report standalone measured training and test wall times, excluding the shared data preparation, upload, and one-time CUDA extension compilation.

## E271 · Separate depth error from prediction coverage

Reuse the E226 checkpoints and held-out frames. This command requires the same runtime and the existing gsplat extension.

```bash
root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
source "$root/FastGS/runtime.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
python "$root/slam-deploy/mid360_gs/audit_tum_depth.py" "$data" "$data/results/E271-audit" \
    "lm=$root/lightning-lm/runs/E226-repeat/map/point_cloud.ply" \
    "lic=$root/Gaussian-LIC2/runs/E226/map/point_cloud.ply" \
    "instant=$root/InstantGS-repro/runs/E226-final/point_cloud/iteration_1000/point_cloud.ply" \
    "fastgs=$root/FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply"
```

Use `common_alpha50` in `summary.json` to compare depth errors on the same pixels. Report prediction coverage as each method's `covered_alpha50.pixels` divided by `all_with_penalty.pixels`. The latter group reproduces the E226 score, and `missing_contribution_m` gives the part of its mean absolute error attributable to the 5 m fallback. `per-frame.csv` retains pixel counts and error sums. These scores use the shared renderer on exported maps. Backend-specific depth renderers and published benchmark scores require their own evaluation protocols.

## E273 · Gaussian-LIC2 with SPNet completion

Download the `Large_300.pth` linked by the [Gaussian-LIC2 project](https://github.com/APRIL-ZJU/Gaussian-LIC#installation) locally. Upload it to `Gaussian-LIC2/official/src/Gaussian-LIC/ckpt/` alongside the SPNet source supplied by that project. The checkpoint used here has SHA-256 `e4a3dbaae1aff425c26db6083cb6ea8e1d6f13d719cc567054b2522b3bf84559`.

The E226 packet reader supplies the same 499 RGB images, sparse Kinect samples, intrinsics, and fixed poses. The variant preserves the mapper's upstream depth bias check, edge filter and empty-patch selection. CUDA PyTorch runs SPNet before mapping and saves the completed depth in meters for every training packet. The mapper loads those predictions at the original completion call site. Depth supervision continues to use the original sparse samples. Only `depth_completion` changes in the saved E226 training configuration.

```bash
root=$HOME/remotecode-bit
scripts=$root/slam-deploy/mid360_gs
data=$root/datasets/tum/E226
lic=$root/Gaussian-LIC2/runs
run=E273-repeat
out=$data/results/$run
bash "$scripts/build.sh" lic-spnet
source "$root/FastGS/runtime.sh"
python "$scripts/measure_run.py" "$out" \
    "bash $scripts/train_lic_spnet_tum.sh $run $data $lic/E226/config.yaml" \
    "bash $scripts/test_tum_rgbd.sh lic $run $data $out"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
python "$scripts/audit_tum_depth.py" "$data" "$out/depth-audit" \
    "off=$lic/E226/map/point_cloud.ply" "on=$lic/$run/map/point_cloud.ply"
```

Training wall time includes SPNet initialization, inference, prediction writes, and map optimization. The standalone 72-frame scorer measures test wall time. The paired depth audit is separate. `train.log` records the bias on measured pixels and the selected extra points per frame before map pruning.

## E274 · Unbiased Surfel on the fixed TUM split

Clone [Unbiased Surfel](https://github.com/XiaoXinyyx/Unbiased_Surfel) locally at `0d41037c474f5e1cdc1dc697aa7e4651029243fd`. Initialize its surfel rasterizer submodule at `b6c7b7afcd134fac7327dd4ba6d9a8b9316ca4f8` and upload the source tree to `UnbiasedSurfel/upstream` on Naga. Build that rasterizer into a method-specific Python directory using the cached CUDA environment. The runner reuses the deployed FastGS simple-KNN, InfiniSplat v2 OpenCV, and Faster-GS Matplotlib dependencies.

```bash
root=$HOME/remotecode-bit
method=$root/UnbiasedSurfel
scripts=$root/slam-deploy/mid360_gs
data=$root/datasets/tum/E226
run=$method/runs/E274
out=$data/results/E274
source "$root/InstantGS-repro/activate.sh"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
python -m pip install --no-build-isolation --no-index --no-deps \
    --target "$method/python" "$method/upstream/submodules/diff-surfel-rasterization"
python "$scripts/measure_run.py" "$out" \
    "bash $scripts/run_unbiased_surfel_tum.sh train $data $run $out" \
    "bash $scripts/run_unbiased_surfel_tum.sh test $data $run $out"
source "$root/FastGS/runtime.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
python "$scripts/audit_tum_depth.py" "$data" "$out/depth-audit" \
    "FastGS=$root/FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply" \
    "Gaussian-LIC2=$root/Gaussian-LIC2/runs/E226/map/point_cloud.ply" \
    --native "UnbiasedSurfel=$out/native"
```

The runner verifies the upstream split against the existing lists before training. Upstream training uses the 30,000-iteration defaults, native resolution and the frozen RGB-D point seed from training views. The training command stages the same point positions and colors with the zero normal fields required by the upstream PLY reader. Optimization uses RGB and the method's own normal and depth convergence regularizers. Held-out depth is read during scoring. Unbiased Surfel yields native RGB, optical-axis surface depth, and accumulated alpha. The two 3DGS references yield expected optical-axis depth from gsplat. The audit compares each method's depth on the same sensor-valid pixels with accumulated alpha at least 0.5 in all three renders. Test wall time includes native rendering, prediction writes and standalone scoring. The paired depth audit, initial dependency compilation, and preparation of the shared inputs are measured outside the training and test timers.

For the depth readout control, apply `unbiased_surfel_expected_depth.patch` from the upstream directory with `git apply --ignore-space-change`. The patch exposes the expected depth already computed by the renderer. Invoke `render_unbiased_surfel_tum.py -s "$run/tum" -m "$run" -r 1 --eval --data_device cpu --expected-depth --output "$out/expected"` with the native method Python environment from the runner's test stage. Repeat the same audit in a fresh output directory and add `--native "UnbiasedSurfel-ED=$out/expected"` to include both readouts from the same trained map.

## E275 · Sparse Kinect depth completion

Prepare the [MapAnything source](https://github.com/facebookresearch/map-anything/tree/b9e220cd778b8559e8a868a553bc6890e684ae94), [MapAnything checkpoint](https://huggingface.co/facebook/map-anything/tree/a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa), [DINOv2 source](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) and Python dependencies locally. Upload these to the authorized Naga instance. MapAnything's checkpoint already includes its encoder weights. The CPU projection baseline and the SPNet variant reuse E226 inputs and the E273 SPNet checkpoint, respectively.

```bash
root=$HOME/remotecode-bit
map=$root/MapAnything
data=$root/datasets/tum/E226
out=$data/results/E275
script=$root/slam-deploy/mid360_gs/compare_tum_depth_completion.py
ckpt=$root/Gaussian-LIC2/official/src/Gaussian-LIC/ckpt
source "$root/InstantGS-repro/activate.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$root/FastGS/python"
mkdir "$out"
python "$script" prepare "$data" "$out/inputs"
python "$script" predict "$data" "$out/projection" "$out/inputs" projection
python "$script" predict "$data" "$out/spnet" "$out/inputs" spnet \
    --weights "$ckpt/Large_300.pth" --spnet-source "$ckpt"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$map/upstream:$map/python:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/FasterGS/python:$root/SGS-SLAM/python"
python "$script" predict "$data" "$out/mapanything" "$out/inputs" mapanything \
    --weights "$map/weights" --dinov2-source "$map/dinov2"
python "$script" audit "$data" "$out/comparison" "$out/inputs" \
    "projection=$out/projection" "spnet=$out/spnet" "mapanything=$out/mapanything"
```

The prepare stage projects the closest eight training scans plus any training scans assigned to each query by nearest time. It keeps the nearest positive camera-axis depth per pixel in the E226 range of 0.4–5 m. Three predictors receive the same target depth map. The projection baseline propagates the nearest sample up to two pixels. SPNet receives the query RGB. MapAnything also receives the three closest RGB context views and the fixed camera parameters. Padding to 644×490 preserves every sparse input and is removed when exporting predictions. The benchmark uses the unmasked neural outputs and defines coverage by finite positive depth. The comparison uses only withheld sensor-valid pixels without a projected prompt, with additional statistics on the common coverage. The timings report shared projection, model load, per-view processing and full prediction stage including file I/O separately. Paired RGB images from the held-out views serve as inference queries, and their Kinect depth files are opened exclusively by the audit.

## E276 · LiDAR-VGGT on the frozen E275 inputs

Place [LiDAR-VGGT](https://github.com/NorwegianSmokedSalmon/LiDAR-VGGT/tree/d25b2352354ee5b5bfbef409d5a4d72f3d6d770f) in `~/remotecode-bit/LiDAR-VGGT/upstream`. Clone the [pinned VGGT revision](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce) locally and upload it with the Git metadata to `upstream/models/repos/vggt` for the upstream version check. Reuse the existing VGGT-1B checkpoint with SHA-256 `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`. Reuse Open3D from GaME and install offline wheels under `LiDAR-VGGT/python`. Naga used `huggingface-hub` 0.34.4, `importlib-metadata` 10.2.0, `janus` 2.1.1, `scikit-learn` 1.5.2, `joblib` 1.4.2 and `threadpoolctl` 3.5.0.

```bash
root=$HOME/remotecode-bit
method=$root/LiDAR-VGGT
data=$root/datasets/tum/E226
old=$data/results/E275
out=$data/results/E276
scripts=$root/slam-deploy/mid360_gs
source "$root/InstantGS-repro/activate.sh"
export PYTHONPATH="$method/upstream:$root/InstantGS-repro/python:$method/python:$root/GaME/dash-compat:$root/FastGS/python:$root/FasterGS/python:$root/InfiniSplat-v2/python:$root/GaME/python:$root/ObjectUpdate/baseline-python:$root/SGS-SLAM/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p "$out"
python "$scripts/predict_tum_lidar_vggt.py" "$data" "$old/inputs" "$out/predictions" \
    "$root/VGGT/checkpoints/model.pt" "$method/upstream/config/config.yaml"
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/comparison" "$old/inputs" \
    "projection=$old/projection" "spnet=$old/spnet" "mapanything=$old/mapanything" \
    "lidar_vggt_baseline=$out/predictions/baseline" \
    "lidar_vggt_correspondence=$out/predictions/correspondence"
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/comparison-correspondence" "$old/inputs" \
    "projection=$old/projection" "spnet=$old/spnet" "mapanything=$old/mapanything" \
    "lidar_vggt_correspondence=$out/predictions/correspondence"
```

Both routes reuse one VGGT forward pass per query with the same four RGB views as E275 MapAnything. Backproject the frozen Kinect prompts into the world using registered TUM intrinsics and the E226 mocap camera poses. The baseline uses the official pose Sim(3), regularized cloud Sim(3), and ICP solvers with a 2.5 cm reference voxel size and 10 cm ICP matching radius for indoor geometry. The correspondence route projects the same anchor cloud into all four cameras, uses the upstream pointmap matcher and RANSAC/Umeyama solver, and uses a 10 cm inlier radius. It keeps up to 2,000 matched pairs per view. To score each variant, reproject the aligned query pointmap into the held-out camera, keep the frontmost depth, and use the same two-pixel nearest-sample fill as the projection baseline. Failed registrations, if any, contribute zero coverage. TUM's mocap and sparse Kinect substitute for LIO and LiDAR. The test measures local metric depth reconstruction, with no trajectory estimation or global loop optimization.

`diagnostics.json` records per-query anchor counts, registration status, and the combined wall time of the shared inference and both registration routes. Each route's timing assigns the full shared VGGT model load and inference to that route so it can be compared with the standalone E275 methods. The separate depth audit uses the unchanged held-out Kinect files.

## E277 · VGGT and DA3 depth heads with matched metric scale

Reuse the pinned VGGT runtime from E276 and the [DA3 code revision](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/41736238f5bced4debf3f2a12375d2466874866d) in `InfiniSplat-v2/da3/src`. Download the official [DA3-LARGE checkpoint and config](https://huggingface.co/depth-anything/DA3-LARGE/tree/c54c26b16ec04d218e8d584ecf4bce082a9fcc20) locally and upload both to `Depth-Anything-3/weights/DA3-LARGE`. The DA3 checkpoint SHA-256 is `eaf2ae06df55889ad23eb245c82e2dd2a30c0cbf7e3d873a118fa5ed27a3e421`.

```bash
root=$HOME/remotecode-bit
method=$root/LiDAR-VGGT
data=$root/datasets/tum/E226
old=$data/results/E275
out=$data/results/E277
scripts=$root/slam-deploy/mid360_gs
source "$root/InstantGS-repro/activate.sh"
export PYTHONPATH="$root/InfiniSplat-v2/da3/src:$method/upstream:$root/InstantGS-repro/python:$method/python:$root/GaME/dash-compat:$root/FastGS/python:$root/FasterGS/python:$root/InfiniSplat-v2/python:$root/GaME/python:$root/ObjectUpdate/baseline-python:$root/SGS-SLAM/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
python "$scripts/predict_tum_foundation_depth.py" "$data" "$old/inputs" "$out/vggt" vggt \
    "$root/VGGT/checkpoints/model.pt"
python "$scripts/predict_tum_foundation_depth.py" "$data" "$old/inputs" "$out/da3" da3 \
    "$root/Depth-Anything-3/weights/DA3-LARGE"
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/comparison" "$old/inputs" \
    "projection=$old/projection" "spnet=$old/spnet" "mapanything=$old/mapanything" \
    "lidar_vggt_correspondence=$data/results/E276/predictions/correspondence" \
    "vggt=$out/vggt" "da3=$out/da3"
```

Each depth head receives the query RGB and the same three training context images used in E276, with a 518-pixel processing long side. Neither forward pass receives depth or camera poses. Resize the predicted query depth to the registered 640×480 frame and set its metric scale to the median of the sparse Kinect depth divided by prediction at the prompt pixels. This is one scalar per query with zero offset. The adapter calls the official DA3 native model and input processor directly, restoring shared tensor aliases from the checkpoint's metadata before strict loading. The depth head outputs receive no pointmap registration, pixel-wise fusion, or confidence rejection. Audit the unchanged anchor-free held-out region, and include the E276 correspondence pipeline as a reference. Timing files separate model load, four-view preprocessing and inference, and scale fitting with writes.

## E279 · Frozen optimized maps on the completion mask

Use the [E278 runtime](../infinisplat_v2/README.md#e278--shared-da3-geometry-and-gaussian-depth-on-tum) with the warmed gsplat extension and InstantGS source on `PYTHONPATH`. Use the saved predictions and maps from the numbered experiments.

```bash
root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
scripts=$root/slam-deploy/mid360_gs
old=$data/results/E275
v=$data/results/E277
f=$data/results/E278/steady/depth
out=$data/results/E279
g=$out/maps/depth
mkdir "$out"
python "$scripts/audit_tum_depth.py" "$data" "$out/maps" \
    "lm=$root/lightning-lm/runs/E226-repeat/map/point_cloud.ply" \
    "lic=$root/Gaussian-LIC2/runs/E226/map/point_cloud.ply" \
    "instant=$root/InstantGS-repro/runs/E226-final/point_cloud/iteration_1000/point_cloud.ply" \
    "fastgs=$root/FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply" \
    "lic_spnet=$root/Gaussian-LIC2/runs/E273/map/point_cloud.ply" \
    --native "surfel=$data/results/E274/native" --export-depth
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/comparison" "$old/inputs" \
    "projection=$old/projection" "spnet=$old/spnet" "mapanything=$old/mapanything" \
    "lidar_vggt_correspondence=$data/results/E276/predictions/correspondence" \
    "vggt=$v/vggt" "da3=$v/da3" "da3_raw=$f/da3_raw" "da3_raw_2px=$f/da3_raw_2px" \
    "infinisplat=$f/infinisplat" "lm=$g/lm" "lic=$g/lic" "instant=$g/instant" \
    "fastgs=$g/fastgs" "lic_spnet=$g/lic_spnet" "surfel=$g/surfel"
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/maps-common" "$old/inputs" \
    "infinisplat=$f/infinisplat" "lm=$g/lm" "lic=$g/lic" "instant=$g/instant" \
    "fastgs=$g/fastgs" "lic_spnet=$g/lic_spnet" "surfel=$g/surfel"
```

The exporter writes gsplat expected optical-axis depth for each PLY, and the saved native surface depth for Unbiased Surfel. Invalid depth or accumulated opacity below 0.5 is stored as zero. The comparison removes the E275 prompt pixels from the evaluation mask for all methods. The timed export measures loading, rendering or native cache reads, and depth writes. Mapping, historical RGB testing and rescoring are reported separately.

## E280 · Half-density completion inputs

Use the [E275 runtime](#e275--sparse-kinect-depth-completion) to thin each training packet before projection. The fixed seed samples approximately half of each frame's existing points without replacement, preserving their pixel and world coordinates. The new dataset directory links the original RGB, calibration, poses, and frame lists. Its native mapper and SPNet reader share the reduced packet files.

```bash
root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
scripts=$root/slam-deploy/mid360_gs
script=$scripts/compare_tum_depth_completion.py
out=$data/results/E280
low=$out/thinned-data
old=$data/results/E275
mkdir -p "$out"
python "$scripts/thin_tum_training_packets.py" "$data" "$low" --keep-fraction 0.5 --seed 280
python "$script" prepare "$low" "$out/inputs"
```

Rerun projection, SPNet and MapAnything as in E275 and LiDAR-VGGT as in E276, using `$out/inputs` for prediction. The primary score uses `$old/inputs` as the mask source, so both densities are tested on the same sensor-valid pixels withheld from the original prompts. Report a secondary check with `$out/inputs` as the mask source to include the pixels whose prompts were removed. Use the old and new prediction directories together in a paired audit for each method to check error on the same covered pixels.

For the Gaussian-LIC2 + SPNet map, use the E273 train command with `$low`, the E226 baseline configuration and run ID `E280`. Keep `$data` for the standalone test. Export the new expected depth via the E279 `--export-depth` option and compare it with the cached E273 map depths in `$data/results/E279/maps/depth/lic_spnet` using the E275 mask and common coverage. No other maps or standalone RGB-only models require new inference.

## E281 · SPNet surface initialization with native InstantGS optimization

With the E226 split, E273 SPNet weights, and existing InstantGS and gsplat runtimes on Naga, upload the Python entry points and the runner to `~/remotecode-bit/slam-deploy/mid360_gs`. Use a fresh result directory.

```bash
root=$HOME/remotecode-bit
bash "$root/slam-deploy/mid360_gs/run_tum_instant_surface.sh" \
    "$root/datasets/tum/E226/results/E281"
```

The three branches use the TUM 499/72 train/test split, the native 1,000-iteration InstantGS schedule, and the same RGB optimization, camera parameters and rasterizer. The raw branch uses the original E226 point seed. Both SPNet branches predict every sixth training frame and project the sampled depth to world space. A candidate needs depth agreement in at least one neighboring training keyframe. A 2.5 cm voxel filter retains the original measured seeds and selects representatives from supported predictions in previously empty voxels.

The fused branch uses InstantGS's default initial covariances. The surface branch fits local PCA frames on the same seed, initializes planar neighborhoods with tangential axes and a thickness based on normal-direction spread, and keeps the native optimizer's initial covariance elsewhere. The adapter initializes parameters immediately before InstantGS registers the training storage, using the original InstantGS schedule, density control, and renderer. `initial-shapes.json` reports the applied covariances. `total.seconds` spans preparation through the 72-frame render and RGB scoring within each variant. The last depth audit is timed separately from those branch totals and compares the same E275 sensor-valid pixels across the three maps.

## E282 · Observed versus completed depth refinement

Reuse the E281 repeat surface seed and warm gsplat runtime. The runner builds one native InstantGS checkpoint and evaluates it before refinement. Three refinements start from this same checkpoint.

```bash
root=$HOME/remotecode-bit
bash "$root/slam-deploy/mid360_gs/run_tum_instant_depth.sh" \
    "$root/datasets/tum/E226/results/E282"
```

All refinements optimize Gaussian centers for one pass through the 499 native-resolution training frames, with four views per step (125 steps). The same fixed order, RGB loss, and optimizer settings apply to RGB-only, observed-depth and full-depth variants. The observed-depth variant reads only registered Kinect samples from the original training packets. The full-depth variant uses every finite SPNet prediction in the 0.4–5 m range, with measured samples replacing predictions at their pixels. Depth supervision uses alpha-normalized camera-axis depth with alpha at least 0.5 and a smooth L1 loss (3 cm transition, shared coefficient 0.25). The full-depth loss averages over the union of observed and completed pixels. Colors, rotations, scales, opacity, and Gaussian count are held fixed.

The official InstantGS CUDA optimizer runs the initial stage, and the short continuation uses the existing differentiable gsplat renderer. The runner measures fresh all-frame SPNet computation separately. Each continuation records its wall time from the common checkpoint through refinement and testing. The held-out RGB and Kinect evaluation uses E281's camera split and E275's common-pixel mask.

## E283 · Depth supervision inside the InstantGS training loop

Upload the gradient patch, build script, training entry point, and runner to `~/remotecode-bit/slam-deploy/mid360_gs`. Use the E281 repeat surface seed and the full training-frame SPNet predictions from E282.

```bash
root=$HOME/remotecode-bit
scripts=$root/slam-deploy/mid360_gs
data=$root/datasets/tum/E226
stage=$root/InstantGS-repro/depth-training-e283
bash "$scripts/build_instantgs_depth.sh" "$stage"
bash "$scripts/run_tum_instant_joint_depth.sh" "$stage" "$data/results/E283/joint" \
    "$data/results/E282-final/spnet"
```

The build stages a separate copy of InstantGS and compiles the CUDA extension without the viewer. In all three variants, the original RGB rasterizer and training loop manage the same batches, resolution schedule, Gaussian learning rates, density events, and EMA. The depth-enabled branches render expected camera-axis depth at the current training resolution using gsplat. A single native Adam update consumes the sum of the RGB and depth gradients. Depth gradients apply to positions, log-scale, orientation, and opacity logits. RGB also trains the color coefficients. The existing RGB-based density statistics keep their original definition. The same depth callback is called for any replayed batch after a rasterizer capacity retry.

Only training frames provide targets. The sparse variant uses Kinect packet depths. The full variant adds valid SPNet predictions at other pixels. At lower resolution the nearest measured sample to each coarse pixel center takes priority, with the center-nearest SPNet prediction as the full variant's fallback. Both losses use the same alpha mask (at least 0.5), Smooth L1 transition (0.03 m), and depth weight (0.25). The run logs depth supervision coverage by stage. Per-branch total wall time covers training input load, optimization, and held-out evaluation. Building the extension, producing SPNet predictions, preparing the shared seed, and the separate common-pixel depth audit are outside the branch totals.

## E284 · Measured-only initialization with training-time depth supervision

Reuse the E283 CUDA build and pass `--compare-seeds` to the runner. It retrains the E283 sparse-depth control with the fused seed and trains the measured-only branch with the original Kinect seed PLY. Both branches apply the same local PCA flattening rule to their own seed neighborhoods. They use the same camera split, RGB and sparse-depth losses, and native InstantGS schedule. The final depth audit compares both new maps and the archived E283 sparse-depth map on their shared held-out Kinect pixels. The runner measures preparation of the measured-only seed separately from the training and testing wall time.

```bash
root=$HOME/remotecode-bit
bash "$root/slam-deploy/mid360_gs/run_tum_instant_joint_depth.sh" \
    "$root/InstantGS-repro/depth-training-e283" "$root/datasets/tum/E226/results/E284" --compare-seeds
```

## E285 · Density events and held-out depth outliers

Rebuild the isolated E283 CUDA extension with `--trace-density`. The trace is enabled only for runs with `INSTANTGS_TRACE_DENSITY=1`. Each row records a committed density event from the trainer, including births, removals, and the resulting population. Retries that do not commit are excluded. Structure splits count every emitted child and the removed parent. Long-axis splits count one new slot and reuse the parent slot for the other child. Removal counts assign overlapping flags to split replacement, the structural mask, the optimizer mask, and finally the remaining opacity or scale rule, in that order.

```bash
root=$HOME/remotecode-bit
scripts=$root/slam-deploy/mid360_gs
data=$root/datasets/tum/E226
out=$data/results/E285
stage=$root/InstantGS-repro/depth-training-e283
mkdir -p "$out"
bash "$scripts/build_instantgs_depth.sh" "$stage" --trace-density
INSTANTGS_TRACE_DENSITY=1 bash "$scripts/run_tum_instant_joint_depth.sh" "$stage" "$out/traced" --compare-seeds
source "$root/FastGS/runtime.sh"
python "$scripts/diagnose_tum_depth_tail.py" "$data" "$out/depth-tail" \
    "fused=$data/results/E284/depth/depth/fused_observed" \
    "measured=$data/results/E284/depth/depth/measured_observed" \
    "fused_repeat3=$data/results/E284/repeat-3/depth/depth/fused_observed" \
    "measured_repeat3=$data/results/E284/repeat-3/depth/depth/measured_observed"
```

The depth diagnostic reuses the original E284 predictions and separates measured coverage from the penalty on missing rays. It reports the absolute error distribution and squared-error shares. A depth edge is a jump of at least 0.15 m between valid neighboring Kinect values, expanded by three pixels. The diagnostic stores spatial error and missing masks for the frames with the largest respective squared-error terms.

## E286 · Per-ray compositing and the first main depth layer

Use the fixed E284 measured-only map from repeat 3. The entry point examines the five holdout frames with the largest covered squared error and keeps alpha-qualified pixels with absolute expected-depth error above 0.50 m. It reconstructs the forward weights from the same packed gsplat tile lists, pixel footprint, alpha cutoff, and front-to-back transmittance. It checks the reconstructed expected depth and opacity against the scoring renderer before reporting results.

```bash
root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
source "$root/FastGS/runtime.sh"
cd "$root/InstantGS-repro/src"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
mkdir -p "$data/results/E286"
python "$root/slam-deploy/mid360_gs/diagnose_tum_ray_layers.py" "$data" \
    "$data/results/E284/repeat-3/measured_observed/point_cloud/iteration_1000/point_cloud.ply" \
    "$data/results/E286/confirmed" 000448.png 000168.png 000160.png 000136.png 000360.png
```

The main layer is the foremost 10 cm depth window containing at least 30% of the normalized ray weight. Use its weighted median as the representative depth. The sensitivity runs use 7.5 cm with 35% and 15 cm with 25%. A Kinect-depth match means within 10 cm. The mixing category requires a match and at least 20% weight at least 25 cm from that first layer. The surface-offset categories require a main layer at least 25 cm from Kinect and under 10% weight near Kinect. The combined category also requires the expected depth to move at least 20 cm from the main layer and at least 20% weight outside the 25 cm neighborhood. The remaining rays stay unresolved. For independently supported references, reproject the Kinect depth point into the four neighboring holdout frames and require two to agree within 5 cm in a 3×3 neighborhood.

## E287 · MapAnything with depth prompts in all four views

Reuse the E275 camera split, target depth prompts, and model weights. For each holdout query, project the same training point pool into its three context views using their own camera poses. Each context pixel keeps the nearest projected camera-axis depth. Freeze the 72 target prompts and use the E275 audit for all three arms. SPNet takes the target alone. Both MapAnything arms take the same four views and camera parameters.

```bash
root=$HOME/remotecode-bit
map=$root/MapAnything
data=$root/datasets/tum/E226
old=$data/results/E275
out=$data/results/E287
mkdir "$out"
script=$root/slam-deploy/mid360_gs/compare_tum_depth_completion.py
ckpt=$root/Gaussian-LIC2/official/src/Gaussian-LIC/ckpt
source "$root/InstantGS-repro/activate.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$root/FastGS/python"
python "$script" prepare-context "$data" "$out/context-inputs" "$old/inputs"
python "$script" predict "$data" "$out/spnet" "$old/inputs" spnet --weights "$ckpt/Large_300.pth" --spnet-source "$ckpt"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$map/upstream:$map/python:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/Faster-GS/python:$root/SGS-SLAM/python"
python "$script" predict "$data" "$out/query-only" "$old/inputs" mapanything --weights "$map/weights" --dinov2-source "$map/dinov2"
python "$script" predict "$data" "$out/all-views" "$old/inputs" mapanything --weights "$map/weights" --dinov2-source "$map/dinov2" --context-inputs "$out/context-inputs"
python "$script" audit "$data" "$out/comparison" "$old/inputs" "spnet=$out/spnet" "query_only=$out/query-only" "all_views=$out/all-views"
```

The all-view arm writes the target depth and a separate array with three context maps per query. The context order is stored in `context-inputs/context.json`. The three context images come from training, so the original audit scores only the target. Each branch logs per-query processing wall time and its full prediction wall time. The latter includes loading the model and saving the requested outputs. The extra context projection is timed separately.

## E288 · Natural depth holes with measured support in neighboring views

Keep the E275 target prompts and E287 context prompts, fixed camera poses, and 72 held-out RGB images. Both models write the same four depth maps per query. SPNet processes each view independently using its own RGB and sparse prompt. MapAnything processes the four views together. Reuse the deployed weights and GPU runtime.

```bash
root=$HOME/remotecode-bit
map=$root/MapAnything
data=$root/datasets/tum/E226
old=$data/results/E275/inputs
context=$data/results/E287/context-inputs
out=$data/results/E288
mkdir "$out"
script=$root/slam-deploy/mid360_gs
ckpt=$root/Gaussian-LIC2/official/src/Gaussian-LIC/ckpt
source "$root/InstantGS-repro/activate.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$root/FastGS/python"
python "$script/compare_tum_depth_completion.py" predict "$data" "$out/spnet" "$old" spnet --weights "$ckpt/Large_300.pth" --spnet-source "$ckpt" --context-inputs "$context"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$map/upstream:$map/python:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/Faster-GS/python:$root/SGS-SLAM/python"
python "$script/compare_tum_depth_completion.py" predict "$data" "$out/mapanything" "$old" mapanything --weights "$map/weights" --dinov2-source "$map/dinov2" --context-inputs "$context"
python "$script/audit_tum_supported_depth_holes.py" "$data" "$old" "$context" "$out/spnet" "$out/mapanything" "$out/comparison"
```

The audit first selects connected regions of at least 64 pixels whose target pixels are at least 5 pixels from a sparse prompt. A target Kinect point must project into at least one context camera with two measured points within 8 pixels and 3 cm of its projected depth. An observed nearer surface in the 3×3 projection neighborhood invalidates the correspondence. Kinect depth is used for the audit only. For valid correspondences, compare the target prediction with the context prediction transformed back to the target camera's optical-axis depth. Evaluate cross-view errors on pairs that both methods predict. Repeat the audit with 3- and 8-pixel hole thresholds and with support from two context views. The paired intervals resample blocks of six consecutive target frames.

## E309 · Four-way TUM InstantGS depth supervision

Use the E283 CUDA build, E284 measured surface seed, E281 repeat fused surface seed, and E282-final SPNet predictions. Stage the updated runner and the depth entry point that accepts `--completion-weight` with the existing TUM helpers. An alternate helper directory can be selected with `TUM_INSTANT_SCRIPTS`. Use fresh result directories.

```bash
root="$HOME/remotecode-bit"
scripts="$root/slam-deploy/mid360_gs"
data="$root/datasets/tum/E226"
stage="$root/InstantGS-repro/depth-training-e283"
audit=()
for id in E309 E309-repeat-2 E309-repeat-3; do
    bash "$scripts/run_tum_instant_joint_depth.sh" "$stage" \
        "$data/results/$id" "$data/results/E282-final/spnet" --four-way
    for arm in measured_observed observed full weak_completion; do
        audit+=("${id}_${arm}=$data/results/$id/depth/depth/$arm")
    done
done
source "$root/FastGS/runtime.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$data/results/E309/common-12" \
    "$data/results/E275/inputs" "${audit[@]}"
```

All arms use the same frozen 499/72 split and native InstantGS schedule. A uses the measured seed, B uses the fused seed, and both use measured training depth. C and D reuse B's seed and fill the same missing training pixels with SPNet. C uses one mean with weight 0.25. D uses separate measured and predicted means with weights 0.25 and 0.05. Pair RGB metrics by the test image name. Report depth on the intersection of all twelve maps and report independently covered pixels separately. Branch wall time includes training and the first held-out scoring pass. Cached seed construction, SPNet inference, warm-up and subsequent common-depth audits are measured separately.

## E310 · Five InstantGS arms at two measured-depth densities

Reuse E281 repeat for the native 1% RGB-only arm and E309 for the four 1% depth-supervised arms. For 0.5%, stage the E280 half-density training packets with the existing camera and split files. Build the raw point cloud from the first six fields of each of the nine-float packet rows, using `prepare_tum_rgbd.write_seed` with its original 2.5 cm voxel size. Keep the original 72 test images and Kinect depths. Run SPNet on all 499 of the half-density training frames. Use every sixth prediction to build the fused seed with `prepare_tum_surface_seed.py` and the whole cache for depth supervision. Use that same seed builder without the predictions to produce the measured initialization for the supervised arm.

Point the runner at the prepared data, seed and prediction directories. The native arm uses the upstream InstantGS RGB trainer and the raw measured point cloud, with default shape initialization.

```bash
root="$HOME/remotecode-bit"
scripts="$root/slam-deploy/mid360_gs"
out="$root/datasets/tum/E226/results"
prep="$out/E310-input"
export TUM_INSTANT_DATA="$prep/data"
export TUM_INSTANT_MEASURED_SEED="$prep/measured-seed"
export TUM_INSTANT_FUSED_SEED="$prep/fused-seed"
export TUM_INSTANT_EVAL_INPUTS="$out/E275/inputs"
for id in E310 E310-repeat-2 E310-repeat-3; do
    bash "$scripts/run_tum_instant_joint_depth.sh" "$root/InstantGS-repro/depth-training-e283" \
        "$out/$id" "$prep/spnet" --five-way
done
```

Pair RGB measures by frame. For geometry, use the E275 mask and the same common coverage over the E281 native baseline, all E309 renders, and the E310 renders. Report per-map depth coverage alongside the common error. Record shared SPNet inference and seed preparation separately from timed training and scoring.

## E311 · VGGT-Omega metric depth at two prompt densities

Stage [VGGT-Omega upstream](https://github.com/facebookresearch/vggt-omega/tree/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6) under `VGGT-Omega/upstream` and the local checkpoint under `VGGT-Omega/weights` on Naga. This run uses the original 1B-512 release from the [public mirror](https://huggingface.co/1kaiser/vggt-omega-jax/blob/main/vggt_omega_1b_512.pt), SHA-256 `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934`. Keep it distinct from the authors' later 1B-416 benchmarking checkpoint. Reuse the E277 PyTorch environment and append the Omega source to its Python path.

```bash
root="$HOME/remotecode-bit"
data="$root/datasets/tum/E226"
scripts="$root/slam-deploy/mid360_gs"
old="$data/results/E275"
low="$data/results/E280"
out="$data/results/E311"
omega="$root/VGGT-Omega"
source "$root/InstantGS-repro/activate.sh"
export PYTHONPATH="$omega/upstream:$root/FastGS/python:$root/InfiniSplat-v2/python:$root/FasterGS/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
python "$scripts/predict_tum_foundation_depth.py" "$data" "$old/inputs" "$out/omega_1pct" \
    vggt-omega "$omega/weights/vggt_omega_1b_512.pt" --omega-resolution 512
python "$scripts/predict_tum_foundation_depth.py" "$data" "$low/inputs" "$out/omega_halfpct" \
    vggt-omega "$omega/weights/vggt_omega_1b_512.pt" --omega-resolution 512
python "$scripts/compare_tum_depth_completion.py" audit "$data" "$out/comparison" "$old/inputs" \
    "omega_1pct=$out/omega_1pct" "omega_halfpct=$out/omega_halfpct" \
    "vggt=$data/results/E277/vggt" "da3=$data/results/E277/da3" "spnet=$old/spnet"
```

Use the same target and three context RGB views as E277. The official balanced loader uses the 512 pixel budget. Apply the same median scale fit using the projected Kinect prompts at each density. Both runs exclude the original E275 prompt pixels from scoring. Timing includes model load, preprocessing, inference, scale fitting and depth export, with prompt preparation and scoring timed separately.

## E312 · MapAnything without depth prompts

Reuse the E287 model, DINOv2 checkout, four RGB views, known metric poses and camera intrinsics. Transfer the updated comparison script to the run directory on Naga. The new arm omits `depth_z` from all four input views and exports the same four predictions as the all-view depth arm. The E275 inputs directory supplies view metadata during inference and the frozen mask during scoring.

```bash
root="$HOME/remotecode-bit"
data="$root/datasets/tum/E226"
map="$root/MapAnything"
old="$data/results/E275"
baseline="$data/results/E287"
out="$data/results/E312"
script="$out/compare_tum_depth_completion.py"
py="$root/InstantGS-repro/env/bin/python"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$map/upstream:$map/python:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/Faster-GS/python:$root/SGS-SLAM/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
"$py" "$script" predict "$data" "$out/no-depth" "$old/inputs" mapanything-no-depth \
    --weights "$map/weights" --dinov2-source "$map/dinov2"
"$py" "$script" audit "$data" "$out/comparison" "$old/inputs" \
    "no_depth=$out/no-depth" "query_only=$baseline/query-only" \
    "all_views=$baseline/all-views" "spnet=$old/spnet"
```

Score the native metric depth from the model on the 72 target views. The comparison uses the same 15,363,358 Kinect evaluation pixels as E287. The prediction timer covers model load, prediction and export. Scoring runs after that timer stops.

## E313 · Depth Pro 2-L metric depth

Stage the [pinned Apple source](https://github.com/apple-aiml-research/ml-depth-pro-2/tree/aa389cbb0b74341664ed663a0966c859905cd6c0) under `DepthPro2/upstream` and copy `predict_tum_depth_pro_2.py` to `DepthPro2`. Download the [Depth Pro 2-L config and checkpoint](https://huggingface.co/apple/DepthPro2-L/tree/849dc5461267e0bc006ec63ab46920ea1ed98702) locally. Place them in `DepthPro2/weights` as `config.json` and `depthpro2-l.safetensors`. The checkpoint SHA-256 is `d799d8a91f2e8dc91715f9b33a405a1ff0727212041d206ebbb04e6c1424ff9f`. The existing Naga PyTorch runtime provides the tensor and image dependencies. Install the local PyAV 16.0.1 Linux wheel with `pip install --no-deps --no-index --target "$HOME/remotecode-bit/DepthPro2/python" /path/to/wheel`.

```bash
root="$HOME/remotecode-bit"
data="$root/datasets/tum/E226"
res="$data/results"
run="$root/DepthPro2"
out="$res/E313"
py="$root/InstantGS-repro/env/bin/python"
mkdir -p "$out"
export PYTHONPATH="$run/upstream/src:$run/python:$root/MapAnything/python:$root/InfiniSplat-v2/python:$root/FastGS/python:$root/FasterGS/python:$root/Faster-GS/python:$root/SGS-SLAM/python:$root/slam-deploy/mid360_gs"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
"$py" "$run/predict_tum_depth_pro_2.py" "$data" "$res/E275/inputs" \
    "$run/weights" "$out/depth-pro-2-l"
"$py" "$res/E312/compare_tum_depth_completion.py" audit "$data" "$out/comparison" "$res/E275/inputs" \
    "depth_pro_2_l=$out/depth-pro-2-l" "mapanything_no_depth=$res/E312/no-depth" \
    "mapanything_all_views=$res/E287/all-views" "spnet=$res/E275/spnet" "omega=$res/E311/omega_1pct"
```

Use the 72 registered 640×480 target RGB images independently with the benchmark focal length of 525 px and BF16 autocast. The model returns optical-axis depth in meters from the focal length. Score that depth on the fixed E275 region. For the summary table, compute prediction time as the recorded wall time minus the recorded model-load time for each run. This covers preprocessing, inference, any scale fit or registration, and output export. Sparse prompt generation and depth scoring occur separately.
