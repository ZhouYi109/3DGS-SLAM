# InstantGS 离线复现

目标是复现 [InstantGS 论文](https://arxiv.org/abs/2612.29510) 表 1 的两个预设。独立运行 [官方工程](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2)，不修改 SLAM 前后端。输入是带 COLMAP 标定和稀疏点云的图像。训练时间不包含采集、SfM、数据预处理、导出、渲染或评分。

## 离线准备

在联网客户端获取源代码及依赖并上传到 Linux GPU 工作目录。默认工作目录为 `~/remotecode-bit/InstantGS-repro`，可通过 `IGROOT` 改写。安装使用该目录下的以下文件。

- `bin/micromamba` 为 Linux x86-64 可执行文件。本目录的 `source.lock` 来自官方 `environment.yml`，包含 160 个公开 Conda 包的 URL 和 MD5。在联网客户端按 URL 下载并校验各包后放到 `packages/{linux-64,noarch}/`，把锁文件和包一起传到工作目录。pip 部分由安装脚本执行。
- `upstream.tar.gz` 的顶层须包含 `setup.py`、`viewer/` 和 `instantgs/`。将同一份归档解压到 `src/`，执行脚本和编译始终使用同一版本。
- 按官方 README 准备 `src/data/{mipnerf360,tandt,db}`，可符号链接到外部数据目录。保留原始 COLMAP 二进制文件和对应图片。Mip-NeRF360 室外用 images_4，室内用 images_2。
- 将 [VGG16](https://download.pytorch.org/models/vgg16-397923af.pth) 和 [LPIPS 标定权重](https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth) 按原文件名放到 `torch/hub/checkpoints/`。二者仅用于指标计算。
- 将本目录下的 shell 和 Python 脚本放入工作目录。用 `bash install.sh` 创建环境、编译并检查扩展。默认编译架构为 RTX 4090 的 8.9，换架构时先指定 `TORCH_CUDA_ARCH_LIST`。

## 运行

在部署目录执行以下命令，使用一个未占用的实验 ID。脚本拒绝覆盖现有目录。

```bash
bash benchmark.sh IGS-002
python3 summarize.py runs/IGS-002 --check-files
```

单独使用官方脚本时，先在 Bash 中执行 `source activate.sh`，它会切换到源码目录。默认档和 Quality 档分别运行 1000、1600 轮。每 8 张留出 1 张测试，按场景等权汇总。FPS 来自官方 render.py，同步测量并跳过每场景前 5 帧。

产物在 `runs/<ID>/`，包括环境记录、两档日志、`eval/`、`eval_quality/` 和 `summary.json`。每个场景包含配置、PLY、渲染图、真值图、逐帧及平均指标。仅取回 JSON 时省略 `--check-files`。资料和实验输出均放在仓库之外。
