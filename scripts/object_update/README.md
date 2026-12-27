# Object-level map compression under rearrangement

This prototype works on a fixed 3DGS map. It predicts which details may be needed at alternative object placements. It does not estimate pose, segment objects, or reconstruct never-observed surfaces. The current tests use translations and pseudo-instance identifiers.

## Main algorithm

1. Each object has one categorical placement variable shared by its Gaussians. For a ray hit at placement s of object g, accumulate its same-placement prefix transmittance U. The m-th visibility moment equals p(g,s) times (alpha U)^m times the product over other objects h of sum_t p(h,t) U(h,t)^m. The segmented scans in `placement.categorical` implement this integral. Different objects are assumed independent. Competing for the same slot violates that assumption.
2. The selected motion objective `arrival_cap` accumulates the second moment at non-original placements only. `exact` adds the expected squared change at the original position. The latter is an ablation for motion. The binary deletion case has a separate experiment. `frozen_move` keeps the other objects fixed while moving one object at a time.
3. Rank deletions under a fixed count and a maximum allowed loss of original isolated-object contribution energy. `edit_budget.constrained` limits total proxy loss to 110% of the minimum at that count. The returned dual gap refers only to the additive proxy. It gives no bound on RGB, individual objects or the complete compositing error.

## Existing inputs on the user-opened Naga RTX 4090

Copy the GPU Python sources into `~/remotecode-bit/ObjectUpdate/`. The first argument to the GPU programs points to its parent containing these existing inputs.

- `datasets/mid360/E038/{sparse/0/images.bin,images,train.txt,test.txt}`, Lightning-LM camera poses, rectified 640×400 RGB, fx=fy=700, cx=320, cy=200.
- `FastGS/runs/E038/point_cloud/iteration_30000/point_cloud.ply` with 205,635 Gaussians and third-order spherical harmonics.
- `FlashSplat/runs/E053/labels.npy` aligned to PLY rows. IDs 0 and 1 are fixed. The binary experiments assume IDs below 512. IDs represent pseudo-instances, not verified mobile objects.
- Existing InstantGS Python environment and cached VGG LPIPS weights, gsplat and build cache from InfiniSplat-v2. No training or network access is required for these experiments.

Use a new common output parent for a repeat. Keep sibling run names unchanged within it. Scripts read stored plans from the specified sibling runs.

```bash
base="$HOME/remotecode-bit"
root="$base/InfiniSplat-v2"
source "$base/InstantGS-repro/activate.sh"
export PYTHONPATH="$root:$root/python:$root/upstream/InfiniSplat_v2/src:$root/da3/src:$base/InstantGS-repro/src"
export TORCH_EXTENSIONS_DIR="$root/torch_extensions" TORCH_CUDA_ARCH_LIST=8.9
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$base/ObjectUpdate"
out=runs-repeat
python marginal.py
python exposure_test.py .. "$out/E074"
python switch_kernel.py .. "$out/E075"
python specific.py .. "$out/E077"
python edit_budget.py .. "$out/E078"
python validation.py .. "$out/E080"
python placement.py .. "$out/E081"
python placement_audit.py .. "$out/E083"
python controlled.py .. "$out/E084"
python confirm.py .. "$out/E085"
python gallery.py .. "$out/E085"
```

For the final motion comparison run only E081, E085 and the gallery. E081 generates the placement set and runs an enumerative correctness test. E085 uses new combinations after selecting masks. GPU accumulation and runtime may vary across hardware. An assertion verifies that recomputed full-response masks match E081. E085 saves boolean selection masks indexed by (retention ratio, method). Apply each mask to every aligned field of the original map. No held-out RGB or realized layout is a scoring input. The 97 calibration views are train[::12] with one rotating sample per 4×4 block. Each test split contains 166 frames.

## CPU geometry controls

Acquire [ObChange](https://researchdata.tuwien.at/records/y3ggy-hxp10) locally as `ObChange.zip` (MD5 76b5f6e899fe30d2d7830507e6d05410). Use a separate local working directory with that archive and Python 3.12, NumPy, SciPy, Pillow and scikit-learn. The commands below assume the sibling project layout.

```powershell
$src = '../../Remote-Code/scripts/object_update'
python "$src/prepare_ob.py"
python "$src/orbit.py"
python "$src/reveal.py"
```

E076 estimates contact-band membership from annotated proposals and pose pairs. E082 includes all E079 methods plus a fixed-object control. It tests the *removal* special case with five virtual orthographic views of old points. Only the later support plane supplies the recall target. This is a real revisit geometry proxy, separate from the RGB relocation study.

## Reading and auditing results

- E074–E078 test shared removal switches, a transmittance refit kernel, targeted priors and constrained selection. In E078, groups 0–3 are targeted and group 4 is an additional global-prior stress test.
- E080 reports static held-out RGB and a separate out-of-prior translation stress test. E081 and E084 share six layouts. E083 verifies E081 masks and reports single-method static runtimes. E085 evaluates eight new layouts at 0 and 15 cm displacement errors and 50% and 75% retention. These layouts share one scene and trajectory.
- Static RGB scores are means of per-image scores. Timed single-method runs start after loading and warmup. Wall time includes the compression and static RGB test. It excludes original training, labels and the separate simulated-edit evaluation.
- Synthetic edit PSNR compares a compressed edit to the corresponding uncompressed edit. The ROI comprises pixels changing by at least 15/255 in any channel between the original and edited uncompressed renders. Sum per-pixel mean RGB squared errors over all qualifying pixels before converting to dB. Real post-move RGB was not available.
- To verify archived CSV and JSON, run `python audit_results.py /path/to/ObjectUpdate` where that folder contains `runs/E079` through `runs/E085`. No GPU or ML packages are needed. The audit recomputes `static.csv` and `edit.csv` and checks paired images, repeated runs, count and cost records, disjoint layout draws, and support recall.
