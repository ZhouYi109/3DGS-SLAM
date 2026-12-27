# MID360 三条 3DGS 建图链路

固定相机位姿的公开 RGB-D 四后端测试见 [TUM RGB-D 入口](README_tum_rgbd.md)。

输入为 E034 的两条 `imu.tum` 和 E035 的原始抽帧、帧时间及相机系雷达缓存。保留两条轨迹共同覆盖的 331 个相机时刻，曝光补偿为 +400 µs。校正后的针孔图像为 640×400，内参为 700、700、320、200。使用标定外参和 MID360 名义杆臂合成相机位姿，用轨迹在各雷达点采样时刻插值校正运动。像素冲突保留最近点，深度为光轴方向的米制深度。

| 入口 | 输入轨迹 | 后端 |
|---|---|---|
| `map.sh lm` | Lightning-LM | 调用 Lightning-LM 的原生 GSMapping 与离线 NDT 锚点建图，固定相机位姿及外参 |
| `map.sh lic` | FAST-LIVO2 | 按帧构造官方 Gaussian-LIC2 的 Frame，含 BGR 图像、float32 米制深度、相机到世界位姿、世界系 XYZRGB 点云，直接调用官方建图循环。输入结束即保存 |
| `instant.sh` | Lightning-LM | 将轨迹转成 InstantGS 所需的 COLMAP 二进制相机及位姿格式，用 5 cm 体素采样后的训练视角着色雷达点初始化 |

Python 数据准备和对比依赖 NumPy、SciPy 与 Pillow。执行位置为本仓库根目录。

```powershell
python scripts/mid360_gs/prepare.py ../remotecode-bit
```

把数据目录 `datasets/mid360/E036` 同步到 BIT 共享目录。把本目录同步为 Naga 内的 `~/remotecode-bit/slam-deploy/mid360_gs`。以下命令在用户开启的 Naga 实例里运行。每次使用新输出名。

```bash
cd ~/remotecode-bit/slam-deploy/mid360_gs
bash build.sh lm
bash build.sh lic
bash map.sh lm E036-Naga
bash map.sh lic E036-Naga
bash instant.sh E036-Naga
~/remotecode-bit/InstantGS-repro/env/bin/python compare_renders.py ~/remotecode-bit E036-Naga
```

构建使用已有 E033 的 Lightning-LM 动态库、官方 Gaussian-LIC2 编译对象及其匹配的官方 LibTorch 2.1.2+cu121。兼容环境位于 `slam-deploy/E036`，含已有 Ubuntu Jammy 离线依赖，InstantGS 单独使用自己的环境。重复执行时构建只需在依赖或适配代码变化后重跑。各项目的 `runs/<输出名>` 含模型、配置和渲染。共同视角的 PSNR 与图像对照保存在 `datasets/mid360/<输出名>`。

Lightning-LM 与 Gaussian-LIC2 用奇数索引图像训练，InstantGS 每八张留出一张。共同比较基于原始的去畸变 PNG 与三个后端写出的渲染，原生后端写 JPEG，InstantGS 写 PNG。三者训练视角数量、迭代预算和雷达先验用法不同。共同视角仅指 RGB 图像没有进训练损失。原生后端可从对应时刻的几何或着色点获取先验。
