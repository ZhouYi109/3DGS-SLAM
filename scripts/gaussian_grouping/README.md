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
