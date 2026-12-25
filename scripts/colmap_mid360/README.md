# E035 · MID360 outdoor / COLMAP

在独立的 remotecode-bit/COLMAP 目录中放置本目录脚本。相邻 datasets/mid360/ 包含 mid360-outdoor-1.bag 与 calib.json。使用空的 E035 目录，避免混用历史数据库。抽帧与雷达缓存需要 ROS1 rosbag、Pillow、NumPy 和 SciPy，重建使用 pycolmap 4.2.1。可在两台机器之间复制 E035 目录接续运行。

```sh
python3 extract.py
python3 rays.py
python3 sfm.py
python3 export.py
python3 global_sfm.py
python3 export.py E035/global/0 E035/global_poses
python3 compare.py E035/global_poses
```

- /left_camera/image 从 0 开始每四帧取一帧，原始纳秒时间见 frames.csv。固定 OPENCV 相机内参和畸变，SIFT 配对使用间隔 1–6、9、14 及首尾各 16 张交叉匹配。sparse/0 和 global/0 分别为增量和全局模型，两者都只用图像和内参。
- export.py 对至少四视图且误差低于 1.5 px 的点做深度比估计。使用曝光偏移 +0.4 ms 和 ±50 ms 雷达点，未做运动补偿。每帧至少八个有效匹配，取各帧中位数的中位数。仅估一个尺度，无法消除局部漂移。
- TUM 每行是秒、位置 xyz、四元数 xyzw。camera_raw.tum 为相机到原始 SfM 世界的变换，位置单位任意。camera_m.tum 为相对首帧光心的米制位姿。imu_m.tum 按标定和 E034 的 MID360 名义杆臂换算到首帧 IMU 系，时间加 400 µs。
- compare.py 读取相邻 FAST-LIVO2 和 lightning-lm 目录中 E034 的 imu.tum。按时间交集插值平移和球面插值旋转，各轨迹只归一化起始位姿。common.csv 为同时刻位姿，common.json 给出首尾相对运动，tracks.svg 展示初始 IMU 的 XY 投影。旋转角取相对旋转的主角，RPY 采用 SciPy xyz 外旋。两条前端均未参与重建或尺度估计。
