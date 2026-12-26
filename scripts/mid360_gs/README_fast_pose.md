# E039 · FAST-LIVO2 位姿 → InstantGS 和 FastGS

复用 E038 的 1157 张训练图、166 张测试图与标定。用 E038 已导出的 FAST-LIVO2 光学相机位姿替换 LM 位姿。在 FAST-LIVO2 世界系内，把训练帧逐帧着色雷达数据合并并按 5 cm 体素采样，测试帧的点云不参与初始化。两套后端共享这份初始点云。InstantGS 为默认 1000 步，FastGS 为 30000 步，分别与各自的 E038 LM 实验一致。

在用户开启的 Naga 中运行。部署脚本位于 `~/remotecode-bit/slam-deploy/mid360_gs`。

```bash
cd ~/remotecode-bit/slam-deploy/mid360_gs
bash run_fast_pose.sh instant
bash run_fast_pose.sh fastgs
```

两个后端的独立 `runs/E039` 目录分别含模型、测试 PNG、逐帧指标、三个平均指标和 timing.json。计时用单调墙钟，训练含数据加载和模型保存，测试含模型重载、渲染、写图和统一 PSNR、SSIM、VGG LPIPS 计算。总耗时覆盖两个阶段，排除共用数据准备。
