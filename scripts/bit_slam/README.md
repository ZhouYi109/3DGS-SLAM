# BIT RTX 4090 上的三套 SLAM 工程

在 Windows 执行 `ssh bit-4090`。每个工程有自己的源码、run.sh 和 runs 目录。launchers 下的脚本分别部署为各工程的 run.sh。历史 E033 结果保留原位置。共用库留在 slam-deploy，原入口仍支持转发。ROS 1 使用独立本地端口。

```bash
cd ~/remotecode-bit
bash lightning-lm/run.sh
bash FAST-LIVO2/run.sh
bash Gaussian-LIC2/run.sh
bash Gaussian-LIC2/run.sh --local
```

|命令参数|实际入口|主要输出|
|---|---|---|
|lightning|[Lightning-LM](https://github.com/gaoxiang12/lightning-lm/tree/46a7b8884f1ac845f6b13fd4d12f0f6b55daee3c) 的 run_slam_offline，ROS 2 Humble，启用 CUDA 3DGS|map/global.pcd、map/gs3d/point_cloud.ply、training_curve.csv|
|fast|本仓库 FAST-LIVO2 的 mapping_r3live_hku.launch，含压缩图解码|r3live_hku.txt、r3live_hku_camera_tum.txt|
|lic2|本仓库 Coco-LIC 与 [Gaussian-LIC2 上游](https://github.com/APRIL-ZJU/Gaussian-LIC/tree/793b9bcb5dfdf8d114f3626b010c7fdb9df04740) 的独立后端|map/point_cloud.ply、gt、render、render_depth|
|lic2-local|同一 Coco-LIC 与本仓库 external/Gaussian-LIC 研究版|同上，另含研究版日志|

默认输入为 R3LIVE hku_park_00 的 11.9 秒开头片段。FAST-LIVO2 和两个 LIC 入口的第二个参数可指定同标定及话题的 ROS 1 bag。Lightning-LM 使用转换为 SQLite3 的 ROS 2 db3，第三个参数可传自定义 YAML。短包配置 `bit_r3live_smoke.yaml` 沿用上游 HKU 模板和本仓库 Coco-LIC 的 R3LIVE 相机参数，仅做 60 次视图采样，批量为 2。完整实验需按序列核实标定、话题和训练预算。未启用深度补全或外部掩码模型。FAST-LIVO2 与 Coco-LIC 自身仍写入源码下的日志或缓存，避免同时启动同一前端的多个任务。

## MID360 纯前端

分别使用 `bash ~/remotecode-bit/FAST-LIVO2/mid360/run.sh` 和 `bash ~/remotecode-bit/lightning-lm/mid360/run.sh`。默认读 datasets/mid360 下的 mid360-outdoor-1.bag 和 mid360.db3，可传入其他同标定文件的路径。第二份数据在客户端用 rosbags.convert 导出 SQLite3，仅保留 /livox/lidar 与 /livox/imu。两个入口都输出各自 runs 下的 imu.tum，未调用闭环、全局地图或高斯后端。

将 fast、lightning 目录内容分别放入相应工程的 mid360 目录。编译 Lightning-LM 主工程后，在 Humble 环境执行 `python3 ~/remotecode-bit/lightning-lm/mid360/build.py`。它使用现有 Ninja 的前端编译参数生成独立程序。FAST-LIVO2 使用原程序，输入原始 RGB 图像和硬件标定，图像时间按现有实现加 0.0004 秒。两边均使用 [MID360 的雷达到 IMU 标称外参](https://github.com/hku-mars/FAST_LIO/blob/main/config/mid360.yaml)。

本机执行 `python compare_frontends.py FAST轨迹 Lightning轨迹 输出目录`，依赖 NumPy。取时间交集，平移线性插值，四元数最短弧插值。各自计算起点逆变换乘终点，差值为 Lightning 减 FAST。姿态差为相对旋转的主角，RPY 按 ZYX 顺序分解。

## 已部署目录和构建

以 `~/remotecode-bit` 为根目录。Ubuntu 22.04、GCC 11、CUDA 12.1、官方 C++11 ABI LibTorch 2.1.2+cu121、SM 89。ROS 1 使用 Ubuntu 软件包。ROS 2 Humble 解包至 `slam-deploy/ros2/opt/ros/humble`，由 `/opt/ros/humble` 指向它。Lightning-LM 使用 Pangolin 0.9.3 和 TensorRT 10.13.3.9。依赖和源码在本机获取后上传。重建容器时需要恢复系统依赖和 ROS 2 链接。

在 `slam-deploy` 里保留源码快照、依赖、离线包清单与本机型构建命令。已安装依赖时，在该目录下分别执行 `bash fast5.sh`、`bash co2b.sh`、`bash gs2.sh`、`bash lig.sh` 可重编四个组件。工作区分别为 `../FAST-LIVO2`、`../Gaussian-LIC2/coco`、`../Gaussian-LIC2/gs`、`../lightning-lm`。独立官方版在 `../Gaussian-LIC2/official`，重编可在此工作区运行 `catkin_make -j2`，使用已生成的 CMake 缓存。

初次准备独立官方版时使用 `python3 prepare_lic2.py Gaussian-LIC-master external/Gaussian-LIC ../Gaussian-LIC2/official/src/Gaussian-LIC`。该脚本复制上游源码，复用本仓库构建文件和 OpenCV 兼容头，移除强制创建 TensorRT 深度补全引擎的路径，设置 R3LIVE 的 `depth_completion: false`。脚本拒绝覆盖已有目录。默认入口未引入本地研究版的建图策略。
