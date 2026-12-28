# E226 · Fixed-pose backend benchmark on TUM RGB-D

Download [Freiburg1 desk](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/) locally. Use its Kinect RGB and registered depth images with the motion-capture RGB camera trajectory. See the [official file format and calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).

```powershell
python scripts/mid360_gs/prepare_tum_rgbd.py <rgbd_dataset_freiburg1_desk> <output/E226>
```

The preparation tool pairs RGB and depth one-to-one within 20 ms and interpolates the motion-capture pose at the RGB timestamp. It holds out every eighth paired image, including index zero. The standard TUM unrectified pinhole calibration is used, with the principal point expressed in pixel-edge coordinates. Training depth maps are sampled on a rotating 10-pixel lattice and unprojected to world coordinates. Lightning-LM and Gaussian-LIC2 receive the training samples through the existing geometry packet bridge. InstantGS and FastGS use the same packet samples fused with 2.5 cm voxel sampling for seed initialization. The test depth files are isolated in `test_depth/` and opened only by the evaluator.

Upload the prepared data and these scripts from the local machine. Use the existing Naga deployment and previously built backends. For each run, use a fresh output identifier such as E226.

```bash
root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
scripts=$root/slam-deploy/mid360_gs
source "$root/FastGS/runtime.sh"
for method in lm lic instant fastgs; do
    out=$data/results/$method
    python "$scripts/measure_run.py" "$out" \
        "bash $scripts/train_tum_rgbd.sh $method E226 $data" \
        "bash $scripts/test_tum_rgbd.sh $method E226 $data $out"
done
```

The trainers use the existing backend configurations and each method's default iteration budget from the MID360 comparison. All output PLY files are rendered under one camera convention and one gsplat RGB and expected optical-axis depth evaluator. InstantGS's quantized spherical-harmonic coefficients are decoded by its native PLY loader. RGB metrics are image means. Depth MAE and RMSE weight each valid Kinect pixel equally across the held-out sequence. Depth is valid between 0.4 and 5 m inclusive. A prediction with accumulated alpha below 0.5 or without a finite positive depth uses a 5 m fallback for the error calculation. Also report the fraction of sensor-valid pixels with a covered predicted depth. Report standalone measured training and test wall times, excluding the shared data preparation, upload, and one-time CUDA extension compilation.

## E271 · Separate depth error from prediction coverage

Reuse the E226 checkpoints and held-out frames. This command requires the same runtime and the existing gsplat extension.

```bash
root=$HOME/remotecode-bit
data=$root/datasets/tum/E226
source "$root/FastGS/runtime.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
python "$root/slam-deploy/mid360_gs/audit_tum_depth.py" "$data" "$data/results/E271-audit" \
    "lm=$root/lightning-lm/runs/E226-repeat/map/point_cloud.ply" \
    "lic=$root/Gaussian-LIC2/runs/E226/map/point_cloud.ply" \
    "instant=$root/InstantGS-repro/runs/E226-final/point_cloud/iteration_1000/point_cloud.ply" \
    "fastgs=$root/FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply"
```

Use `common_alpha50` in `summary.json` to compare depth errors on the same pixels. Report prediction coverage as each method's `covered_alpha50.pixels` divided by `all_with_penalty.pixels`. The latter group reproduces the E226 score, and `missing_contribution_m` gives the part of its mean absolute error attributable to the 5 m fallback. `per-frame.csv` retains pixel counts and error sums. These scores use the shared renderer on exported maps. Backend-specific depth renderers and published benchmark scores require their own evaluation protocols.
