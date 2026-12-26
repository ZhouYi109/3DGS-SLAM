# Faster-GS on MID360

E044 uses the upstream Faster-GS method in NeRFICG with the same 30,000
iterations, 640×400 images, FAST-LIVO2 cameras, 1,157 training frames, 166 test
frames and 582,964 colored LiDAR seed points as E039 FastGS. The training method
uses Faster-GS defaults from the upstream garden template; each method retains
its own algorithm and densification schedule.

- Faster-GS source: `c82a9dc0c4b2224b0ecfc1de76fb7836552a715f`
- NeRFICG source: `ccb5c925b09b8f24eeb0fa4d94b9f26f24730375`

On Naga, extract the upstream snapshots as `faster-gaussian-splatting-main/`
and `nerficg-main/` under `~/remotecode-bit/FasterGS/`. Link the Faster-GS
source at `nerficg-main/src/Methods/FasterGS` and apply
`lazy-dense-init.patch` in the Faster-GS source directory with `patch -p1`.
This defers the RoMa dependency until dense point initialization is enabled.
Upload Linux Python 3.11 wheels
first and install them offline under `python/`. The runtime reuses InstantGS
PyTorch/CUDA, with CUDA library development headers under `headers/` from
the matching conda-forge packages. Build the FasterGSCudaBackend extension and
the NeRFICG MortonEncoding, MultinomialSampling, GaussianSplattingLoss and KNN3D
extensions into `cuda/`. NeRFICG also imports PPISP even when its use during
training is disabled. Build the pinned PPISP source
`df33809f7b3b20ac06de088dfc871b144b8fb54d` into the same directory. Install
these local source packages with `pip install --no-index --no-build-isolation
--no-deps --target "$faster_root/cuda"`. Copy this directory's scripts and
`scripts/mid360_gs/render_metrics.py` into the deployment root.

```bash
r="$HOME/remotecode-bit/FasterGS"
source "$r/runtime.sh"
python "$r/prepare.py" "$HOME/remotecode-bit/datasets/mid360/E039" "$r/data/E039"
mkdir -p "$r/runs/E044"
python -u "$r/run.py" "$r" "$r/data/E039" "$r/runs/E044"
```

The runner saves the checkpoint and PLY, renders the test split using the
native Faster-GS renderer, and invokes the common PNG evaluator for PSNR, SSIM
and VGG LPIPS. Wall-clock times exclude CUDA compilation and input preparation.
