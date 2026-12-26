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
