# FlashSplat on Naga

Use the existing `bit-4090` entry. The independent project is
`~/remotecode-bit/FlashSplat`.

- FlashSplat source: [3e3b147](https://github.com/florinshen/FlashSplat/tree/3e3b14786333bf0163ba1b8541e86a3765112d7d)
- FlashSplat CUDA rasterizer: `189c483ffa33dd6d5661343ce496df0c6eb80a0c`
- Standard rasterizer imported by upstream: `8829d14f814fccdaf840b7b0f3021a616583c0a1`
- Standard rasterizer GLM dependency: `5c46b9c07008ae65cb81ab79cd677ecc1934b903`

Acquire the sources locally and upload them. Put the pinned rasterizers
under the upstream `source/submodules/` paths and GLM under
`source/submodules/diff-gaussian-rasterization/third_party/glm/`.
Install the extensions offline on Naga:

```bash
cd ~/remotecode-bit/FlashSplat
source ./runtime.sh
python -m pip install --no-index --no-deps --no-build-isolation \
    --target "$flash_root/python" ./submodules/flashsplat-rasterization \
    ./submodules/diff-gaussian-rasterization
bash "$flash_root/run.sh" E048-repeat
```

The existing Gaussian Grouping environment supplies the import of
`simple_knn`. FlashSplat loads the E047 PLY into its geometry model;
its training-time KNN routine is unused. The benchmark uses the E038 LM
camera parameters and the E047 mask labels. It calls the upstream
FlashSplat CUDA path and `multi_instance_opt` on the fixed geometry and
exports one signed label per input vertex in PLY order. Label 0 represents
background and label −1 indicates no winning class.

The full run uses 1,157 training masks. Batch timing uses three distinct
contiguous windows per budget (3, 5, 10, 20, 50 views) on the same loaded global map. Counts include host
to device mask transfers and votes, and solve timings include the upstream
majority assignment. Selection of change regions, mask generation,
map training, and revisitation or geometry fusion are outside this benchmark.
The FlashSplat rasterizer also renders the four held-out RGBs and alpha-composited label colors in
`comparison.jpg` provide a visual check. Timing JSON and CSV are under
`runs/<run name>/`. For a three-view installation check append `--smoke`.

Use `bash ~/remotecode-bit/FlashSplat/run.sh E049-repeat --fastgs` to
label the FastGS E038 map instead. It uses the same LM cameras, frame
split, E047 masks, and timing protocol. The exported labels follow the
FastGS PLY ordering for that run.

## E050 parking-lot instance demo

Place the four `parking_*` source files next to `benchmark.py` on Naga.
The demo uses the E038 FastGS PLY and LM camera poses, the E049 labels
for comparison, and the existing Gaussian Grouping MobileSAM weights.

```bash
root="$HOME/remotecode-bit/FlashSplat"
source "$root/runtime.sh"
python "$root/parking_demo.py" "$root/parking_prompts.json" \
    "$root/runs/E050-repeat" --refine-image
python "$root/parking_report.py" "$root/runs/E050-repeat" "$root/parking_reference.json"
```

The 13 prompted views vote into the map. The runner checks the E038
split and renders six held-out views. The RGB edge refinement is
prompted by the resulting projection and is evaluated as a separate
image-space result. `labels.npy` stores the three-dimensional labels in PLY
order, with 0 for other geometry, 1 for the gray SUV, and 2 for the dark SUV.
The visible-object views apply a categorical mask to the corresponding
FastGS RGB render.

The report compares instance IoU and 3-pixel boundary F1 against hand-drawn
polygons on three held-out views. It averages over the two vehicles and
three frames. E049 groups are matched to the two vehicles using evidence
from the 13 fitting views. Copy the output directory intact and open
`index.html` locally.

## E051 multiview label fitting

Place `parking_distill.py` next to the E050 scripts. Use the completed E050
output directory as the preceding run. The refined E050 output on Naga
is `runs/E050-refine`.

```bash
root="$HOME/remotecode-bit/FlashSplat"
source "$root/runtime.sh"
python "$root/parking_distill.py" "$root/parking_prompts.json" \
    "$root/runs/E050-refine" "$root/runs/E051-repeat" --crop-refine
python "$root/parking_report.py" "$root/runs/E051-repeat" "$root/parking_reference.json"
```

E051 adds projection-prompted SAM masks from nearby training frames to
the 13 manually prompted anchors. The differentiable FlashSplat dependency
fits three class probabilities per Gaussian while keeping the E038
positions, covariances, opacities, and colors fixed. The map-only masks
come from compositing these probabilities and selecting a single class
per pixel. `probabilities.npy` and `labels.npy` follow the original PLY
order. The view-space refinement branch additionally uses the current
image. The report compares both branches against E050 on the same six
reference frames.

## E052 sparse-keyframe fusion and instance opacity

Copy `parking_fusion.py`, `parking_dev_reference.json`, and the current
`parking_distill.py` and `parking_report.py` alongside the E051 scripts.

```bash
root="$HOME/remotecode-bit/FlashSplat"
source "$root/runtime.sh"
python "$root/parking_fusion.py" "$root/parking_prompts.json" \
    "$root/runs/E050-refine" "$root/runs/E051" "$root/runs/E052-repeat" \
    --dev-reference "$root/parking_dev_reference.json"
python "$root/parking_report.py" "$root/runs/E052-repeat" "$root/parking_reference.json"
```

The input poses and Gaussians are identical to E051. The runner uses
MobileSAM at sparse keyframes and at a bounded number of views with weak
propagation. It reprojects masks between posed views using the opacity-weighted
mean surface depth and rejects inconsistent cross-view samples. A diagonal
visibility-weighted initialization precedes a fit of two instance-opacity
channels with the original RGB transmittance. The threshold for each class
is calibrated on the three development views. The six test views are
evaluated separately. The RGB-refined result reads the current evaluation
image at export.

`instance_opacity.npy` has one row per input Gaussian and columns for
the rear and front SUV. `labels.npy` uses the same vertex order as E038.
`--no-depth-gate` disables the depth weighting of Gaussian votes while
retaining depth reprojection. `--steps 0` benchmarks the initializer alone.
The report also counts label swaps and all wrong or missing pixels within
8 pixels of the other instance's hand-drawn contour.

## E053 full-sequence demo

Copy `full_sequence.py` and `full_sequence_report.py` alongside the updated
`parking_fusion.py`. The input is the E038 map and camera list, the E047
training masks, and the E052 parking instance opacity.

```bash
root="$HOME/remotecode-bit/FlashSplat"
source "$root/runtime.sh"
python "$root/full_sequence.py" "$root/runs/E053-repeat"
python "$root/full_sequence_report.py" "$root/runs/E053-repeat" --ffmpeg /path/to/ffmpeg
```

The runner fuses all 1,157 training views using sparse E047 masks, depth
propagation, and a fitted instance opacity. It projects full-map instance
IDs on all 1,323 cameras, including 166 held-out views. The inputs are
class-agnostic tracked masks, which may fragment a physical object or
label background regions. The export keeps the E052 labels for the two
refined SUVs. `ids/` saves one uint16 instance map per camera, and both
NumPy arrays use original PLY row order. The offline page uses
`sequence.mp4`, `heldout.mp4`, and `poster.jpg` from its directory.
