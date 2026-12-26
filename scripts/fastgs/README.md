# FastGS · MID360 / E037

Official FastGS commit `44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f`. The independent project directory is `remotecode-bit/FastGS`. Clone or fetch the upstream source and Linux Python 3.11 wheels locally, then upload them as `upstream/` and `wheels/`. The wheels are torchvision 0.23.0, plyfile, websockets and tqdm. Run in the user-started Naga instance.

```bash
cd ~/remotecode-bit/FastGS
bash install.sh
bash run.sh E037 30000
source runtime.sh
python "$fast_root/score.py" "$HOME/remotecode-bit/datasets/mid360/E036" "$fast_root/runs/E037" 30000
```

The runtime reuses the installed InstantGS Python 3.11, PyTorch 2.8 and CUDA 12.9 compiler. FastGS Python dependencies and its three compiled CUDA extensions live under `FastGS/python`. FastGS uses the E036 images, binary pinhole cameras, fixed Lightning-LM poses and 232422 initial colored LiDAR points. `--eval` holds out one of every eight images, the same split as InstantGS. Training uses the upstream default 30000 iterations. The evaluator verifies the PNG target correspondence before computing per-view PSNR and its arithmetic mean.

The dataset adapter links the E036 images and camera files into `FastGS/data/E037` and writes a copy of the seed PLY with zero-valued normal fields, as expected by the FastGS reader. Seed point positions and colors are preserved. The original E036 data is shared by the other backends.

Run outputs are in `FastGS/runs/E037`, including the PLY, training log, and held-out renders. Use a new run name for a separate execution.
