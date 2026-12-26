# Gaussian Grouping on Naga

The BIT deployment lives in `~/remotecode-bit/GaussianGrouping`. It uses
[Gaussian Grouping](https://github.com/lkeab/gaussian-grouping/tree/0ab60afed3385b717c985af1d30a20f7b0884c89)
at commit `0ab60afed3385b717c985af1d30a20f7b0884c89`, including its bundled
identity-aware CUDA rasterizer and KNN extension. The runtime reuses the
existing Python 3.11, PyTorch 2.8 and CUDA 12.9 environment. The Gaussian
Grouping extensions and scikit-learn are installed under its own `python/`.

Obtain the pinned source, [official ramen archive](https://huggingface.co/mqye/Gaussian-Grouping/blob/main/data/lerf_mask/ramen.zip),
and the Linux CPython 3.11 wheels for scikit-learn 1.5.2, joblib 1.4.2 and
threadpoolctl 3.5.0 locally. Upload them to the project directory along with
the scripts here. Extract the source into `source/`, the data into
`data/`, and the wheels into `wheels/`. On Naga run:

```bash
cd ~/remotecode-bit/GaussianGrouping
source ./runtime.sh
git apply --ignore-space-change \
    "$grouping_root/simple-knn-cuda12.patch" "$grouping_root/wandb-optional.patch"
python -m pip install --no-index --no-deps --target "$grouping_root/python" \
    "$grouping_root"/wheels/*.whl
python -m pip install --no-index --no-build-isolation --no-deps \
    --target "$grouping_root/python" \
    ./submodules/diff-gaussian-rasterization ./submodules/simple-knn
bash "$grouping_root/validate.sh" 7000 ramen-check
```

Decide the run name before launching. Each run creates a new directory under
`runs/`. Validation uses the official split and original image resolution.
It checks RGB and instance-mask rendering from the saved checkpoint, and
checks that the PLY carries all 16 identity features. The color count in
`metrics.csv` checks that the prediction contains multiple groups. PSNR,
SSIM and VGG LPIPS measure the RGB renders. The text-prompt LERF-Mask
benchmark and custom mask generation require additional models.

## MID360 with fixed LM poses

Run `bash ~/remotecode-bit/GaussianGrouping/mid360.sh 7000 E047-repeat` on Naga.
It uses the E038 RGB images, LM poses, and frame lists, plus the FastGS
copy of the E038 colored LiDAR initialization with zero normals. The data
prep step leaves E038 files intact.

For the first run, stage the bundled DEVA source under
`mask-deps/Tracking-Anything-with-DEVA/` and the upstream Segment Anything
Python package at commit `dca509fe793f601edb92606367a655c15ac00fdf` under
`mask-deps/segment_anything/`. Apply the compatibility
patch from `mask-deps/` with
`git apply --unidiff-zero --ignore-space-change ../mobile-sam-encoder.patch`.
Stage the official DEVA and MobileSAM checkpoints at the project root and
the ResNet-18 and ResNet-50 initialization files in the existing
`$TORCH_HOME/hub/checkpoints/` directory. Install the locally acquired
Timm, pycocotools, PuLP, and supervision wheels into the project Python
directory. The tested versions are 0.9.16, 2.0.8, 2.8.0, and 0.6.0.

DEVA generates instance tracks on training images only. E046 used a
limit of 40 historical IDs. The default now lets DEVA accept new
instances throughout the sequence. The conversion retains up to 255
tracked instances by total training pixel count and
uses label 0 for background. Held-out cameras use blank mask placeholders
for the upstream renderer. Treat their predicted masks as qualitative.
`masks.json` records mask coverage, and every run saves RGB metrics, stage
timing, per-view outputs, and the grouped PLY and classifier.
