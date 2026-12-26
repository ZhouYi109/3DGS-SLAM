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
