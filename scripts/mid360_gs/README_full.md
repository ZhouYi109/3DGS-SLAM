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
