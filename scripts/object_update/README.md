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

## E209–E210 · Choosing joint replay states from occlusion

Use the same Naga environment and original E038 map. Both runs share the archived 166 test cameras. The 97 training cameras support eight movable labels, including the two archived car instances. The remaining labels come from compact E053 pseudo-instances. The resulting state experiments are simulated on a captured scene.

```bash
python rearrangement_witness.py .. runs/E209
python rearrangement_shift.py .. runs/E209 runs/E210
```

Trace the ordered splat contributions on one pixel per 4×4 block, rotating the offset by view. Record a stationary Gaussian as historically visible when it makes an absolute contribution of at least 0.015 from two training cameras. A candidate witness pairs such a surface with the movable labels that contribute substantial opacity in front of it. Count only signatures of size two or three in the planner. Greedily select joint removal states that cover previously uncovered signatures. Random controls have three frozen seeds, the same catalog, four two-object states and four three-object states. The single control removes each label separately. The original-only control uses no additional states. Each method ranks splats with the same per-state squared visible weights and the same bound on original-view contribution removed. Outputs retain 50% or 75% of the original splats. All retention masks are saved before scoring.

Evaluate 12 withheld sets of moved labels on 166 fixed cameras. E209 removes the selected labels. E210 translates them in the dominant plane of the training camera positions. E210 reads the masks frozen by E209 and never re-ranks or re-optimizes them. Translations do not enforce collisions. Depth is the camera-space depth of the first Gaussian that pushes cumulative alpha above 0.5. Geometry scoring is limited to rays whose new first surface is deeper, stationary, and historically visible, using the uncompressed edited map as the visibility and depth reference. A joint-only ray cannot be recovered by any single-object replay within the stated depth band. The archived RGB metrics score the original physical arrangement against its actual photographs. Edited layouts have no real post-change RGB or depth ground truth in these runs.

## E211 · Physical revisit of tabletop surfaces

Use the existing ObChange archive and the prepared `objects/index.json` from `prepare_ob.py` with the local CPU environment. From the ObjectUpdate directory run:

```powershell
& ./.venv/Scripts/python.exe ../../Remote-Code/scripts/object_update/rearrangement_obchange.py . runs/E211
```

Use annotated initial tables with at least four distinct movable instances. Approximate the old scan with isotropic point splats and fit using the same five virtual directions for all arms. The two joint arms use the same number of two-object replay states. The real evaluation requires at least three of the initial objects to move more than 12 cm, with identities confirmed in their later visit. Four separate virtual views identify old surface points behind at least two moved objects. A later physical scan must contain a support point within 10 mm of each scored witness after normal-only alignment. Report 10 mm recall by retained old proxy points at a 50% retention ratio. Cases share rooms and some scans. This experiment evaluates the point-cloud geometry proxy and does not report RGB or full-map Gaussian metrics.

## E212–E225 · Optical depth under unknown placements

Run on the same Naga environment with the archived input map. Output directories must be empty.

```bash
python rearrangement_deficit.py .. runs/E209 runs/E212
python rearrangement_shift.py .. runs/E212 runs/E213 --seed 21300
python rearrangement_envelope.py .. runs/E215 runs/E209 runs/E212
python rearrangement_shift.py .. runs/E215 runs/E216 --seed 21600 --certify
python rearrangement_envelope.py .. runs/E218 runs/E209 runs/E212 runs/E215 --seed 21800 --profile
python rearrangement_shift.py .. runs/E218 runs/E219 --seed 21900 --certify
python rearrangement_shift.py .. runs/E218 runs/E220 --seed 22000 --yaw-degrees 60 --certify
python rearrangement_envelope.py .. runs/E221 runs/E209 runs/E212 runs/E215 runs/E218 --seed 22100 --components
python rearrangement_shift.py .. runs/E221 runs/E222 --seed 22200 --certify
python rearrangement_shift.py .. runs/E221 runs/E223 --seed 22300 --yaw-degrees 60 --certify
python rearrangement_shift.py .. runs/E221 runs/E225 --seed 22500 --certify
```

E212 matches the state budget across guided and random joint replays. A training constraint pays a hinge loss for missing optical depth through a narrow depth band around the full edited map's first hit. The loss uses additive per-splat optical depths, and the optimizer accepts a mask exchange only when it reduces the exact loss at the same count and original-layout loss cap. E213 tests the frozen masks at new offsets.

E215 derives the same constraint from the stationary splats in the original ray lists. For a shared rigid edit and the same projected splats, pruning moves the half-opacity first hit farther along a ray or leaves it unchanged. Adding back the retained foreground can only move that hit closer. Thus the full edited hit is a lower bound and the retained stationary-only hit is an upper bound for the compressed edited hit. E216 tests this interval after translations. A certificate of relative error uses the full edited depth and does not certify rays with an infinite or loose stationary bound. E218 additionally constrains the depth of the crossings at optical depths 0.32 and 0.52. The weaker crossings preserve evidence that can contribute to a first hit when shifted foreground supplies the remaining optical depth. The layout catalog and offsets are frozen with separate seeds. E220 also rotates the moved geometry by 30–60 degrees around each instance's median center on the normal to the training trajectory plane. It measures depth only, with no lighting or physical collision simulation.

E221 adds the three optical-depth crossing losses within each object on the original cameras, plus the static terms from E218. The stationary and movable optical depths add under rigid reassembly. The fit uses no combinations of edited object poses. Each movable crossing group has half the weight of a revealed stationary crossing group. E222 and E223 reuse its masks in new translation and rotation stress tests. E225 repeats translation with a separate seed and the same masks and evaluation cameras. For E224, run one arm per process with Bash's `time` to isolate the real wall clock, including standalone Python imports and initialization. Repeat with `--arm random_1`, `--arm random_2`, and `--arm profile` under distinct output directories.

```bash
mkdir -p runs/E224
TIMEFORMAT='%R'
{ time python rearrangement_envelope.py .. runs/E224/components runs/E209 runs/E212 runs/E215 runs/E218 --seed 22100 --arm components --ratio .5 --rgb-only >runs/E224/components.log 2>&1; } 2>runs/E224/components.wall
```

For the point-cloud proxy, run the following from ObjectUpdate with the existing ObChange files.

```powershell
& ./.venv/Scripts/python.exe ../../Remote-Code/scripts/object_update/rearrangement_obdepth.py . runs/E217
```

E214 is the same calculation without the stationary-only arm. Trace depth constraints and 4, 7, and 10 mm against physical points measured in the later scan. The 25% and 50% budgets refer to old point proxies, and physical revisits are never used to fit their retention masks. Report RGB timings only for the GPU experiments. Report the wall time of the full multi-arm script separately from the estimated single-arm time.

## E228 · Component optical depth on TUM RGB-D

Use the E226 Freiburg1 desk package, the FastGS 30,000-step PLY and the
four instance labels from E227. From the E226 training list take every
sixth frame, beginning with the first. Use `manifest.csv` to copy its 84
registered Kinect depth PNGs locally from the original dataset into
`replay_train_depth/` under the matching E226 frame names. Upload that
directory to the existing E226 directory. The E226 test split and depth
files are used for scoring only.

Copy `rearrangement_tum.py` into the existing `ObjectUpdate/` directory.

```bash
root="$HOME/remotecode-bit"
source "$root/FastGS/runtime.sh"
export PYTHONPATH="$root/InstantGS-repro/src:$root/InfiniSplat-v2/python:$root/ObjectUpdate:$root/FlashSplat:$root/slam-deploy/mid360_gs:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$root/InfiniSplat-v2/torch_extensions"
runs="$root/ObjectUpdate/runs"
{ time python -u "$root/ObjectUpdate/rearrangement_tum.py" "$root" "$runs/E228" >"$runs/E228.log" 2>&1; } 2>"$runs/E228.wall"
```

The static energy baseline, disjoint joint-removal replay, stationary
multi-threshold ablation, and component method retain 50% of the same
map. The three constraint-based arms use the same static visibility
energy loss cap. A Gaussian is eligible as a geometry witness if its
rendered contribution aligns with Kinect depth in at least two training
views. The evaluation uses five held-out pairs or triples for removal and
translation under the same 72 camera views. Compare edited first-hit
depth with the full map under the exact same edit. These edited metrics
measure retention of the input map and its historically observed
surfaces. The real RGB and Kinect-depth metrics in `original` measure
the unedited map on the same cameras. `edits.csv` gives paired counts by
camera, layout, and region. All masks refer to source vertex order.

## E229–E231 · More instances and a matched allocation control

Use the [E227 procedure](../flashsplat/README.md#e227-tum-desk-semantic-replay)
again with `tum_desk_extra.json` and a fresh `FlashSplat/runs/E229`
directory. Copy the 32 matching training depth frames under `anchor_depth/`.
The nine prompt IDs in this file are local to the supplemental pass.
`--expanded` assigns IDs 5 through 13 to new labels and preserves E227
where both passes voted. The combined labels are saved under E230.

With the E228 environment and both ObjectUpdate scripts installed, run

```bash
{ time python -u "$root/ObjectUpdate/rearrangement_tum.py" "$root" "$runs/E230" --expanded >"$runs/E230.log" 2>&1; } 2>"$runs/E230.wall"
{ time python -u "$root/ObjectUpdate/tum_matched_control.py" "$root" "$runs/E230" "$runs/E231" >"$runs/E231.log" 2>&1; } 2>"$runs/E231.wall"
```

Five random held-out layouts and five replay controls are drawn first.
The additional challenge layouts prioritize pairs contributing at least
0.35 optical depth each in front of a sensor-supported stationary hit in
training views. The first three qualifying pairs are tested directly,
and the next two are tested with a third object. Layout IDs are bitsets.
Only training views determine the pair ranking. A joint reveal must expose
a known stationary hit that no single removal reaches within the depth
band. `joint_reveal` counts camera-pixel-layout triples. `unique_joint`
counts each camera-pixel once, taking the first qualifying layout with
random layouts first. Consecutive cameras can see the same surface.

E231 uses the exact stationary subset of the E230 component mask. It also
fixes the number selected for every movable ID and replaces their
selection with the highest original-view contribution energies in each
ID. This paired geometry diagnostic uses the same offsets, layouts,
cameras and sampling phases as E230. The first-hit reference remains
the uncompressed, identically edited map.

## E232–E233 · Foreground allocation with a frozen background

Install `tum_allocate.py` alongside the updated `rearrangement_tum.py`.
Use the E228 runtime and E230 outputs, including the original E230 masks.

```bash
{ time python -u "$root/ObjectUpdate/tum_allocate.py" "$root" "$runs/E230" "$runs/E232" >"$runs/E232.log" 2>&1; } 2>"$runs/E232.wall"
{ time python -u "$root/ObjectUpdate/tum_allocate.py" "$root" "$runs/E230" "$runs/E233" --verify "$runs/E232" --seed 23301 >"$runs/E233.log" 2>&1; } 2>"$runs/E233.wall"
```

Both treatments start from the E230 stationary mask and preserve its
entire background vertex subset. Using only calibration cameras, compute
each object's optical depth deficits and rank exchanges by the reduction
in those deficits. The fixed treatment selects within the original
per-instance quotas. The adaptive treatment selects across all movable
vertices at the same total count. Both enforce a cap of 1.1 times the
minimum discarded original-view visibility energy at this count. Only
exchanges lowering the exact aggregate training deficit are accepted.

E232 records the three masks and the original-view RGB-D metrics. E233
reuses these masks and draws fresh XY translations of 20–45 cm for the
same ten layouts. The two edit CSVs count gains and losses relative to
the stationary mask on identical rays. Although the background subset is
fixed, other contributors can affect a ray's first hit. Report both
net changes and losses on previously successful rays.

## E234–E237 · Coupled first arrivals

Use the E228 runtime, E230 labels and masks, E232 adaptive mask and both
E232/E233 frozen offset files. Install `tum_coupling.py` alongside the
updated `rearrangement_tum.py`. Each invocation needs a fresh output path.

```bash
runs=$root/ObjectUpdate/runs
run_coupling() {
    local id=$1
    shift
    { time python -u "$root/ObjectUpdate/tum_coupling.py" "$root" "$runs/$id" "$@" >"$runs/$id.log" 2>&1; } 2>"$runs/$id.wall"
}
run_coupling E234
run_coupling E235 --reserve-phases 1
run_coupling E236 --additive
run_coupling E237 --paired
```

On the 84 calibration views, render original and randomly shifted objects
(seed 23400). E234 vetoes proposed E232 removals if they jointly exhaust
the optical thickness required at a mixed reference first hit. E235
considers all foreground vertices, allowing the smallest contributions
to spend the excess above log(2) on each mixed prefix. A single veto
locks a vertex. Both controls keep the count fixed. The guard covers
sampled training prefixes only.

E236 keeps the entire stationary subset. Add the same number of foreground
vertices as E232 added, using either the E232 additions, original visibility
energy, or greedy marginal reduction of the remaining optical thickness
deficit within 5% of a supported full-map first hit. The latter uses both
foreground and background targets and all layers on each training ray.
An extension by unchanged full-map vertices can only advance or preserve
the first hit on a fixed ordered ray. This property does not cover color,
expected depth or agreement with an independently captured edited scene.

Read `summary.json` for original-view scores and timings. Sum CSV counts
separately for each edit, region and method across E232.csv (removal and
translation A) and E233.csv (translation B). The stationary control is
the reference for gained/lost 5% hits and earlier/later depth changes.
Missing crossings have infinite depth. The revealed region is a subset
of all_known_static. Repeated layouts share cameras, so their ray counts
are paired observations, not independent samples.

E237 uses E232 adaptive as the primary reference and E230 stationary
for the second_gained, second_lost and second_later columns. It checks
the exact E236 union and coupled masks against both references. The
anchored variant applies the same deficit selection to the adaptive
subset instead of the stationary subset. Only the union is constructed
to contain both references.

## E238–E242 · Fixed-count optical compensation

Use the E228 runtime, E230 labels, E232 and E233 offsets and the E237
adaptive and anchored masks. Install `tum_compensate.py` and the updated
`rearrangement_tum.py` next to the E237 code. Use new output directories.

```bash
runs=$root/ObjectUpdate/runs
run_exchange() {
    local id=$1
    shift
    { time python -u "$root/ObjectUpdate/tum_compensate.py" "$root" "$runs/$id" "$@" >"$runs/$id.log" 2>&1; } 2>"$runs/$id.wall"
}
run_exchange E238
run_exchange E239 --interior 8
run_exchange E240 --interior 8 --adaptive
run_exchange E241 --interior 16 --adaptive
{ time python -u "$root/ObjectUpdate/tum_delay.py" "$root" "$runs/E242" >"$runs/E242.log" 2>&1; } 2>"$runs/E242.wall"
```

E238 credits additions up to the protected crossing on each training
ray before ranking removals. The three arms use foreground donors, any
donor, or any donor ranked without credit. The last still includes the
same additions at render time. Credit and debit are summed again for
the proposed set. An individual violation can remain if forcing the
requested number of exchanges. Inspect after_credit and held-out CSVs.

E239 uses additional sampling phases to measure background exposure
and transmission after omitting each foreground donor from its own
object. The extended arm adds one quarter as many extra proposals using
the remaining training foreground deficit. All arms end at 46,388.
E240 restricts donors to those with zero sampled background exposure.
The isolated arm additionally requires sufficient object-only opacity
when each donor is omitted. Both shrink the exchange count on batch
conflicts and recompute the available credit from accepted additions.
E241 repeats the E240 rules using all 16 pixel phases for the exposure
estimate. Install `tum_delay.py` for E242. It measures later crossings
in millimeters, then evaluates the frozen masks on a fresh translation
draw with seed 24200. The existing cameras and object sets stay fixed.

On a CPU with the run folders and E237 CSVs, check both frozen controls
and aggregate the paired counters using the standard library.

```bash
python scripts/object_update/audit_tum_compensation.py "$runs" E238 E239 E240 E241
```

The primary reference is E232 adaptive. The second reference is E237
anchored. Passing requires no later background first hit on the supported
rays and at least the E237 moved-object hit count in both layouts.
Unconfirmed static anchors are reported separately. Aggregate increases
in the number of 5% hits alone cannot establish this property. Results
on reused test layouts are exploratory. No held-out rays enter selection.

## E243–E245 · Fitting nearby splats on a shared surface

Use the E228 runtime with E230 labels, the E239 extended mask and
E242 offsets. Install `tum_surface_fit.py` and `tum_surface_reach.py` in
ObjectUpdate. Start each run in a new directory.

```bash
runs=$root/ObjectUpdate/runs
run_surface() {
    local id=$1
    local script=$2
    shift 2
    { time python -u "$root/ObjectUpdate/$script.py" "$root" "$runs/$id" "$@" >"$runs/$id.log" 2>&1; } 2>"$runs/$id.wall"
}
run_surface E243 tum_surface_fit
run_surface E244 tum_surface_fit --guard 1
run_surface E245 tum_surface_reach
```

The fit uses the 84 training calibration cameras. Depth stencils estimate
normal consensus. Pairs must have the same instance label, compatible
normals, small bidirectional point-to-plane error and overlapping local
scale ranges. For each recipient, fit projected optical thickness on
a 7 by 7 grid using damped least squares. Cap tangent displacement at
2 mm, log scale growth at 0.15 and log opacity growth at 0.25.
Rotations and colors stay fixed. E244 checks both footprints on the
original and displaced training views. The error guard vetoes updates
on regressing background rays. The prefix guard vetoes exposure before
either old or new background crossing. This is a sampled training check.

Load `maps.pt` on CPU using torch.load with weights_only=True. It contains
`maps` keyed by method, `degree` and source `indices` for indexing the
E230 labels. Each map is a renderable dictionary with world means,
quaternions, linear scales, opacities and SH coefficients in gsplat
format. The fit times start from the frozen E239 map and its source
cloud. Batch wall times include both arms and the edited evaluations.

Reproject each edited candidate independently, align by pixel, and
compare absolute crossing depth error to E232 on identical full-map
anchors. Count early as well as late regressions. For CPU verification,
copy the CSVs and summaries alongside the earlier runs and execute

```bash
python scripts/object_update/audit_tum_surface.py "$runs/E243"
python scripts/object_update/audit_tum_surface.py "$runs/E244"
```

E245 is an evaluation-only diagnostic. On E239 background regressions
it restores the matched removals exactly in a temporary control and
checks a relaxed footprint bound for the 460 adjustable neighbors.
It never changes or selects the fitted maps. Its per-ray data are
held-out evidence and must stay outside the training pipeline.

## E246–E250 · Score substitutions before selecting removals

Install `tum_replace.py` and the updated `tum_surface_fit.py` alongside the
E243 scripts. Start from E232 adaptive, with E230 labels and calibration.
E239 and E242 are frozen controls read after the maps are written.
Using the E228 runtime, assign each invocation an unused output directory.

```bash
runs=$root/ObjectUpdate/runs
run_replacement() {
    local id=$1
    shift
    { time python -u "$root/ObjectUpdate/tum_replace.py" "$root" "$runs/$id" "$@" >"$runs/$id.log" 2>&1; } 2>"$runs/$id.wall"
}
run_replacement E246
run_replacement E247 --timing 3
run_replacement E248 --dense
run_replacement E249 --strict
run_replacement E250 --margin
```

Screen directed same-instance neighbors using depth-normal agreement,
point-to-plane distance and scale support. Fit each candidate on 12
calibration cameras using samples on both ellipses. Reproject the fitted
ellipse to measure the residual against the original pair. A greedy
matching prevents a Gaussian serving in two exchanges. Spend released
slots on foreground hits from the 84 training views and displaced layouts.
The default upper limit of 352 exchanges matches E239 for comparison.

E246 compares the selected exchanges before and after fitting. E247
repeats selection from disk and checks the chosen triplets without
render evaluation. E248 also uses 640×480 foreground weight images with
sampled ellipse coverage. It compares the joint update with an attenuated
version on the same indices. E249 requires both endpoints to have zero
sampled background exposure. E250 separately reprojects the shortlist
of fitted recipients. On sampled training background rays it bounds the
optical cost of each exchange before the earliest admissible depth and
through the latest one. It checks the aggregate budget before accepting
the list. These limits apply only to the training samples.

For map-producing runs copy the summaries, four CSVs and maps.pt to the
local run folder. Run `python scripts/object_update/audit_tum_surface.py "$runs/E246"`
with the corresponding local path for each run. The maps.pt file also
stores source indices for drop, receive, add and the local residual ratio.
Use total_post_s for time from loading inputs through creating both
candidate maps, excluding file export, interpreter startup and evaluation.
The original E232 map is an existing input. Do not add per-arm totals
when reporting one shared invocation.

## E251–E253 · Pose perturbations in replacement selection

Upload `tum_replace.py`, `tum_surface_fit.py` and `tum_pose_stress.py`.
Reuse the E250 environment and frozen controls.

```bash
run_replacement E251 --perturbations 1
run_replacement E252 --margin --count 234
{ time python -u "$root/ObjectUpdate/tum_pose_stress.py" "$root" "$runs/E253" E250 E251 E252 >"$runs/E253.log" 2>&1; } 2>"$runs/E253.wall"
```

E251 supplements the nominal training stacks with one shared pose draw
per calibration image. Each draw rotates the camera by at most one
degree and translates it by at most 8 mm. Objects rotate around their own
centroids by at most five degrees and move up to 15 mm beyond the existing
synthetic translations. Project both the source cloud and fitted
recipients at the sampled poses. Include their signed optical thickness
changes in the same two-sided cumulative constraint used by E250.
Candidate fitting and foreground addition ranking use the original
training configurations. The perturbation sample affects feasibility
and ranking for the replacements. E252 matches the accepted exchange
count, with its early-depth bound using the shorter addition list.

Audit the E251 and E252 nominal CSVs with `audit_tum_surface.py`. E253 is
evaluation only. It loads the saved maps and samples independent pose
jitter around layout C on the 72 held-out frames using seed 25301.
It reuses the ten object combinations and aligns depth across maps per
pixel. Read `stress.csv` and its summary for counts against E232 and E239.

## E254–E256 · Matched projection and depth-order screening

With the same runtime and frozen inputs, run:

```bash
run_replacement E254 --count 234 --fixed-additions E252 --predict-order
for item in E255:25501 E256:25601; do
    id=${item%:*}
    seed=${item#*:}
    { time python -u "$root/ObjectUpdate/tum_pose_stress.py" "$root" "$runs/$id" \
        E252 E254 --seed "$seed" --control E252 --matched E252 E254 \
        >"$runs/$id.log" 2>&1; } 2>"$runs/$id.wall"
done
```

E254 retains the ordered E252 addition list, requires 234 accepted pairs,
and uses the same fitting method and training margin checks. The ranking
adds the projected optical thickness mismatch per sampled pixel and its
sensitivity to shifts of ±8 mm at the two depth boundaries. This probe
only changes the ranking and does not bound physical pose errors.

E255 and E256 freeze both maps and check the ordered addition list and
unique map sizes before evaluation. Each seed perturbs the same 72 held-out
cameras and ten object combinations around layout C. Archive `summary.json`,
`stress.csv`, the log, and the shell timing. Counts of newly worsened and
repaired rays use E252 as the matched control and the E232 error as the
worsening threshold. E239 is the foreground reference. Run the existing
nominal audit on E254 to check all three unperturbed translations and removal.

## E257–E258 · Matched-coverage sparse revisit pilot

Run both pilots on the local ObjectUpdate CPU environment. E257 generates
three analytic layouts with exact camera poses, rigid asset transforms and
instance IDs. E258 reads the actual registered depth images and robot TF
from the public TU Wien ObChange Kitchen visits 2 and 3. It projects the
dataset's annotated 3D instance labels onto the raw measurements. Those
associations and recorded poses are approximate in the physical run.

```powershell
$root = "../remotecode-bit/ObjectUpdate"
$python = "$root/.venv/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
& $python scripts/object_update/sparse_revisit.py "$root/runs/E257"

$raw = (New-Item -ItemType Directory -Force "$root/obchange-raw").FullName
$url = 'https://researchdata.tuwien.at/records/y3ggy-hxp10/files/Kitchen.zip?download=1'
curl.exe -fL -r 1042825502-1860714781 -o "$raw/kitchen-2.member" "$url"
curl.exe -fL -r 2151882299-2969771578 -o "$raw/kitchen-3.member" "$url"
& $python scripts/object_update/sparse_revisit_obchange.py $root `
    "$raw/kitchen-2.member" "$raw/kitchen-3.member" "$root/runs/E258" --input-mib 780
```

The byte intervals start at the corresponding ZIP local file headers and
each contains a 780 MiB compressed prefix. The reader only consumes depth,
calibration and TF from complete ROS records in that prefix. Prepare the
existing ObChange annotation index as described for E211. Use fresh output
directories for reruns.

All methods share a transported surfel map. Ray thresholding uses direct
depth residuals. Local refinement fits the new patch using nearby
same-instance measurements and ranks by support count and residual. Surface
evidence uses the same fitted geometry and considers corroborating returns,
free-space contradictions, local depth stability, and occlusion. The three
update frames are a subset of five. All methods are scored on the same eight
independent post-rearrangement frames for each layout or visit. The synthetic
evaluation uses a separate analytic depth render. E258 uses raw sensor depth
with at least 0.4 seconds of separation from any selected update frame.

Read `curves.csv` for the discrete sweep and `matched.csv` for the first
crossing of each coverage target with linear interpolation. Coverage is the
fraction of initial depth misses repaired on held-out rays. A false edit maps
an initial inlier outside the depth tolerance. Record both the matched false
edits and the maximum repair coverage. The sweep compares fixed rankings
retrospectively and does not calibrate a deployment threshold.

## E259 · ObChange segmentation and rigid transfer baselines

Prepare the synchronized RGB-D split locally. E259 retains the 12 source fit
frames, 5 revisit fit frames, and 8 revisit holdouts from E258. It adds 8 source
holdouts separated by at least 0.4 s from any source fit frame.

```powershell
& $python scripts/object_update/prepare_ob_baselines.py $root `
    "$root/runs/E258/summary.json" "$root/runs/E259/input"
```

Upload `input` and the five scripts below to a fresh directory on the existing
Naga instance. Reuse MobileSAM, gsplat, FlashSplat and the cached VGG LPIPS
weights from the current deployment.

- `prepare_ob_baselines.py`, `sparse_revisit.py`, `sparse_revisit_obchange.py`
- `ob_rigid_baselines.py`, `run_ob_baselines.py`

```bash
root="$HOME/remotecode-bit"
run="$root/ObjectUpdate/runs/E259"
source "$root/FlashSplat/runtime.sh"
export PYTHONPATH="$run:$root/FastGS/upstream:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
time python "$run/run_ob_baselines.py" "$root" "$run/input" "$run/result"
```

All arms get the same instance identities and MobileSAM box prompts on fit
frames. The boxes are derived from projected official annotations. Source and
revisit point clouds use voxel fusion. The point arms contrast geometric and
RGB-D multi-start trimmed ICP. The Gaussian arms share the RGB-D transform and
the same 1,000-step source cloud, and compare depth-gated center voting with
the upstream FlashSplat optical voting and label solver. The annotated-pose
arms reuse those segmentations and isolate the effect of pose choice. Report
their results as a diagnostic since dataset alignment is approximate.

`summary.json` records instance IoU and counts, depth hit rate including missing
rays, MAE over finite depth predictions, image scores inside the measured crop,
stage timings, and per-instance displacement and rotation errors. Source and
migration metrics have different object support. Check per-view ray counts
before generalizing. Preview panels show the annotated overlay, predicted
overlay, and rendered RGB from left to right. Transfer is rigid replay without
hole-filling, so the exposed background and newly entering objects can be
absent from rendered RGB. Keep the input and generated artifacts outside Git.

## E260 · Additional semantic asset baselines

Reuse the frozen E259 `input/` and `result-v2/` directories. Copy
`ob_semantic_baselines.py` and `ob_saga_affinity.py` to a new E260 directory.
All methods use the same 51,917 source Gaussians and E259 RGB-D ICP pose.
Gaussian Grouping performs identity training with the official rasterizer and
3D consistency loss. The SAGA adapter trains 32-channel scale-gated affinity
features and uses mask-prompt prototypes for instance extraction. In this
controlled run it uses the shared gsplat renderer and disjoint E259 fit masks.
Its affinities have no nested-mask supervision. Both methods reuse MobileSAM.

SAM 2.1 uses the upstream Hiera Small image predictor (commit
`2b90b9f5ceec907a1c18123530e92e794ad901a4`) and the E259 fit boxes, followed
by the official FlashSplat solver. Stage the source under `SAM2/source/`,
the upstream `sam2.1_hiera_small.pt` under `SAM2/`, and the locally prepared
wheels under `SAM2/wheels/`. Install only those wheels with
`python -m pip install --no-index --no-deps --target "$root/SAM2/python" "$root"/SAM2/wheels/*.whl`.
The measured dependencies are Hydra 1.3.2, antlr4 runtime 4.9.3, iopath 0.1.10,
and portalocker 2.10.1. SAM 2 inference uses the existing PyTorch environment.

```bash
root="$HOME/remotecode-bit"
parent="$root/ObjectUpdate/runs/E259"
run="$root/ObjectUpdate/runs/E260"
for method in grouping saga sam2; do
    (
        if [[ "$method" == grouping ]]; then
            source "$root/GaussianGrouping/runtime.sh"
        else
            source "$root/FlashSplat/runtime.sh"
        fi
        export PYTHONPATH="$run:$parent:$root/FastGS/upstream:$PYTHONPATH"
        export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
        time python "$run/ob_semantic_baselines.py" "$method" "$root" "$parent" "$run/$method"
    )
done
```

Read `source`, `rgbd`, and `given_pose` in each `summary.json`. SAM 2.1 also
reports `refitted_pose`, which reruns RGB-D ICP using its new masks in both
visits. Use `rgbd` for comparisons at fixed pose. Compare foreground depth
coverage, hit rate including missing predictions, and MAE over finite rays.
All reference masks and poses used for scoring remain outside fitting apart
from the fit-frame boxes and the explicit annotated-pose diagnostic.

## E261–E263 · ObChange boundary, semantic SLAM, and object pose baselines

On the user-opened Naga, each project has its own directory under
`~/remotecode-bit`. Use the pinned upstream snapshots in `UPSTREAM.txt`.
Fetch source archives, wheels, and model weights locally and upload them.
Use the shared PyTorch 2.8 and CUDA 12.9 runtime with per-project Python
overlays. COB-GS and SGS-SLAM build their own rasterizers in those overlays.
The SGS-SLAM rasterizer is Jonathon Luiten's depth extension at
`cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110`. Use the local torchvision
AlexNet LPIPS weights in the SGS-SLAM torch cache.

```bash
root="$HOME/remotecode-bit"
parent="$root/ObjectUpdate/runs/E259"
asset="$root/COB-GS/Kitchen-scene2-0-004_sugar_box.npz"
source "$root/FlashSplat/runtime.sh"
shared="$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg

(
    base="$root/COB-GS"
    export PYTHONPATH="$base/python:$base/upstream:$parent:$root/ObjectUpdate/runs/E260:$root/FastGS/upstream:$shared"
    cd "$base"
    time python -u ob_cob_baseline.py "$root" "$asset" "$base/runs/E261-repeat"
)
(
    base="$root/SGS-SLAM"
    export PYTHONPATH="$base/python:$base/upstream:$shared"
    export TORCH_HOME="$base/torch" WANDB_MODE=disabled
    time python -u "$base/ob_sgs_smoke.py" "$root" "$base/runs/E262-repeat"
)
(
    base="$root/3DGS-CD"
    deps="$base/dependencies/runtime"
    export PYTHONPATH="$base/python:$base/upstream:$deps:$root/SGS-SLAM/python:$shared"
    export TORCH_HOME="$deps/torch" GSCD_POSE_ONLY=1
    cd "$deps"
    time python -u "$base/ob_gscd_baseline.py" "$root" "$asset" "$base/runs/E263-repeat" --fixed-mask-diagnostic
)
```

E261 transfers the sugar box using the original E259 ICP pose in both arms.
Both start from the same 51,917 Gaussians and use the saved E260 SAM 2.1
masks. COB-GS runs the upstream binary mask rasterizer, alternating photometric
updates and mask updates with 14 passes over the 12 source fit frames. It
uses the upstream split, prune and 0.90 foreground membership rules. E259's
eight held-out frames per visit are reused. Boundary F1 uses a one-pixel
tolerance on the 160×120 depth grid. An old-footprint ray must hit annotated
source object support that is at least 15 mm in front of the observed revisit
background. A residual is a prediction at least 15 mm in front of that
observed background. The paired background measure uses the same valid
reference rays in both arms. Missing predictions fail the 15 mm hit test.

E262 feeds the chronological 12 source fit views and their E260 semantic IDs
to SGS-SLAM's Replica input reader at 320×240. This is a functional RGB-D
tracking and semantic mapping check. Its evaluation renders those same
frames. The 8 source holdouts and the revisit are outside that smoke test.

E263 provides the five revisit RGB fit views, their E259 camera poses, and
renders from the common source Gaussians. It runs 3DGS-CD's change detection,
move-out association, SuperPoint/LightGlue matching and PnP. The adapter
uses the covered projection of the source map for RGB differencing and
passes no instance masks or object poses to this automatic arm. Identifying
the sugar-box candidate and scoring its pose only uses annotations after
fitting. The stock later photometric refinement and map update are outside
this pose-stage experiment. The optional fixed-mask diagnostic isolates the
same pose solver with E260's prompted masks.

Apply `3dgs_cd_tum.patch` to the pinned 3DGS-CD source after normalizing the
four affected Python files to LF if the local checkout uses CRLF. The patch
keeps the unused Nerfstudio pipeline imports out of the pose-stage runtime.
It also handles empty changes and the PyCOLMAP 0.5.0 pose-result format.
Stage the pinned LightGlue and EfficientSAM sources in `dependencies/runtime`
and cache their original SuperPoint, LightGlue and EfficientSAM weights
before execution.

## E264–E270 · Additional TUM rearrangement baselines

Run on the existing `bit-4090` Naga container. Maintain a separate upstream
checkout and dependency directory for each implementation under
`~/remotecode-bit`. Stage source, model weights and wheels locally before
uploading. Run each entry in a fresh Python process because upstream packages
share module names while their CUDA rasterizer interfaces differ.

| Experiment | Adapter | Protocol |
|---|---|---|
| E264 | `ob_asset_extensions.py clean` | Clean-GS preprint `ba5c2fa`, combined color, view and spatial filtering, frozen 3DGS and fixed object pose |
| E265 | `ob_asset_extensions.py light --keep 46388` | LightGaussian `6676b98` significance rasterizer and volume weighting, prune on the 12 source fit views |
| E266 | `ob_asset_extensions.py trace` | Trace3D `7465ad9` GIT split and prune on a tangent-plane conversion of the E259 map, plus representation-only control |
| E267 | `ob_game_revisit.py` | GaME `1c971d6` initialized from source RGB-D, then updated in order with the five revisit fit frames and their fixed SAM masks |
| E268 | `ob_ulf_pose.py` | ULF-Loc `e9f8819`, source landmarks built with SuperPoint and static masks, coarse and fine query pose results for both visits |
| E269 | `ob_semgauss_smoke.py` | SemGauss-SLAM `8e8db0a`, author-provided Replica semantic checkpoint and the same chronological source frames as SGS-SLAM |
| E270 | `plot_ob_baselines.py` | PNG, SVG and CSV built from the locally archived experiment summaries |

For E264–E266, use `python ob_asset_extensions.py METHOD ROOT RUN_DIR`
with the two E259 visits, E260 masks and labels, and the source asset
annotation under `COB-GS`. The five revisit fit frames supplied the common
ICP transform upstream. Source fitting uses only the 12 source masks for
these methods. The evaluation reports 8 held-out frames from each visit.
Clean-GS selects the asset from the full map. LightGaussian uses the
official prune score with volume exponent 0.1 and retains the SAM 2.1 plus
FlashSplat labels on survivors. Trace3D uses upstream GIT votes, ambiguous
split and prune, and a thin normal dimension for unified 3DGS scoring.
The control retains the 2DGS conversion and uses the frozen FlashSplat labels.

E267–E269 accept `ROOT RUN_DIR`. GaME uses the fixed fit folds as keyframes and
a 15 mm change threshold converted into its internal depth scale. It does
not receive an object transform. ULF-Loc estimates camera pose and retains
failed queries in the denominator. SemGauss-SLAM uses the official scene
segmentation head and runs BA within the 12-frame window. Its evaluation is
same-sequence replay, as in E262. Apply `semgauss_tum.patch` to remove the
unused TUM reader and `timm` imports from this upstream revision before
running the Replica input adapter. Wall times in adapter summaries are
measured inside the process. Asset wall time includes one independent replay
of the common reference and any additional controls. Held-out render and
score time is separately available for the method being evaluated.

On Windows after syncing the completed runs, build the figures with
`python scripts/object_update/plot_ob_baselines.py ../remotecode-bit ../remotecode-bit/ObjectUpdate/runs/E270 --font C:/Windows/Fonts/msyh.ttc`.

## E314–E315 · Surface evidence and semantic holdout

Use the FlashSplat runtime on the existing Naga container. Set `ROOT` to the
remote project parent and `ADAPTERS` to the directory containing these two
scripts. Run each adapter in a fresh process:

```bash
source "$ROOT/FlashSplat/runtime.sh"
export PYTHONPATH="$ROOT/FastGS/upstream:$ROOT/ObjectUpdate/runs/E259:$ROOT/ObjectUpdate/runs/E260:$ROOT/COB-GS:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
python "$ADAPTERS/ob_surface_evidence.py" "$ROOT" "$ROOT/ObjectUpdate/runs/E314"
python "$ADAPTERS/ob_semantic_holdout.py" "$ROOT" "$ROOT/ObjectUpdate/runs/E315"
```

E314 freezes the E259 map and the RGB-D ICP transform, then matches the
number of relocated sugar-box Gaussians to E260's FlashSplat assignment.
For each of seven points sampling a Gaussian, the semantic score uses
signed distance to the SAM 2.1 silhouette. The geometric score checks
measured Kinect surfaces and free space before and after the proposed
move. Occlusion and unavailable depth give zero geometric evidence.
The three new arms rank by semantics, geometry, or their average. The
12 source and five revisit fit views are separate from the eight holdouts
per visit. `summary.json` includes paired background-ray flips, separate
from the per-arm comparison to the pre-move map. All four arms share
one base map and the combined ranking timing.

E315 reuses the 12-frame checkpoints E262-b and E269-f without retraining.
It checks each map's pose convention against the training extrinsics and
renders eight source holdouts with gsplat. SGS-SLAM's instance IDs are
rasterized as one-hot votes. SemGauss-SLAM's rendered features are decoded
with the Replica head from its checkpoint. Its category labels have no
direct correspondence to the instance ground truth, so instance IoU is
only scored for SGS-SLAM.

## E316–E317 · Static segmentation

E316 runs on Naga using the official Ramen data and the E045 Gaussian
Grouping checkpoint fitted on the official 131-view split. Reuse the
Gaussian Grouping render produced by its upstream `render.py`, with
all four separate test views. The authors' 30,000-step distribution
has `eval=False` in its saved configuration, so its render is only a
sanity check and is excluded from the held-out comparison. For FlashSplat:

```bash
source "$ROOT/FlashSplat/runtime.sh"
python "$ADAPTERS/ob_flash_static.py" "$ROOT/GaussianGrouping/data/ramen" \
  "$ROOT/GaussianGrouping/runs/E045/point_cloud/iteration_7000/point_cloud.ply" \
  "$ROOT/StaticSemantic/runs/E316/flash-heldout-hard"
```

The native FlashSplat vote rasterizer and solver produce one label per
Gaussian. For display, rasterize per-label opacity as separate channels
and select the strongest class per pixel. Use the same frozen model and
camera parameters for RGB and coverage checks. Gray in the label image
indicates unresolved assignment; consult the RGB and alpha independently
for geometry coverage.

E317 runs the official PointTransformerV3 package with PyTorch 2.10 CPU,
input `pointcept/demo/sample1.npz`, and the released `ptv3_scannet` and
`sonata` weights. The Sonata run needs its official ScanNet-20 linear
probe in the local Hugging Face cache. Point coordinates, color and
normals enter both models. Use:

```bash
python "$ADAPTERS/ob_point_semantic.py" sample1.npz ptv3_scannet ptv3.pth runs/E317/ptv3
python "$ADAPTERS/ob_point_semantic.py" sample1.npz sonata sonata.pth runs/E317/sonata
```

Each run exports an integer label for every input vertex and a confusion
matrix. Mean IoU uses the ten classes present in the annotations and
excludes points without labels. The demo sample's relationship to the
checkpoints' training sets is unspecified. Report it as a demonstration.

## E318–E319 TUM Desk Gaussian segmentation

Use the E226 FastGS snapshot with its 499/72 split for both methods. Prepare
the 24 prompt views and registered training depth from [E227](../flashsplat/README.md#e227-tum-desk-semantic-replay).
The geometry, opacity, and RGB stay frozen. Holdout frames `000144.png` and
`000184.png` provide the qualitative laptop comparison, with laptop masks
from E227 as an additional comparison.

Stage upstream [SAGA](https://github.com/Jumpat/SegAnyGAussians/tree/2d4c5d77c857c956d747e4775d3d72c4ec5dfe16),
[LangSplat](https://github.com/minghanqin/LangSplat/tree/d70edb86df0fcbda19dc0d9739a3e5140a5e65fc),
and [its SAM fork](https://github.com/minghanqin/segment-anything-langsplat/tree/e5dbe4b5616e24f02f15ce5a439a5edf228b3a75)
locally, then upload the source archives. LangSplat reads its source from
`$ROOT/LangSplat/upstream` and the SAM fork from `$ROOT/LangSplat/sam-fork`.
Provide `FlashSplat/sam_vit_l_complete.pth` and the OpenCLIP ViT-B/16
`laion2b_s34b_b88k` checkpoint at `LangSplat/weights/clip-vit-b16.bin`.
Use OpenCLIP 2.24.0 plus ftfy, regex, safetensors, and wcwidth installed
offline into `LangSplat/deps`.

```bash
ROOT="$HOME/remotecode-bit"
ADAPTERS="$ROOT/ObjectUpdate"
source "$ROOT/FastGS/runtime.sh"
export PYTHONPATH="$ROOT/InstantGS-repro/src:$ROOT/InfiniSplat-v2/python:$ROOT/GaussianGrouping/python:$ROOT/FlashSplat:$ADAPTERS:$ADAPTERS/tools:$ROOT/slam-deploy/mid360_gs:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$ROOT/InfiniSplat-v2/torch_extensions"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
python "$ADAPTERS/tum_desk_semantics.py" "$ROOT" saga \
  "$ROOT/SegAnyGaussians/runs/E318" --steps 2400
PYTHONPATH="$ROOT/LangSplat/deps:$PYTHONPATH" \
python "$ADAPTERS/tum_desk_semantics.py" "$ROOT" langsplat \
  "$ROOT/LangSplat/runs/E319" --steps 3200
```

E318 reuses the `ob_saga_affinity.py` gsplat port, learning scale-gated 3D
affinity features and querying a laptop prototype from the 24 prompted
training images. `labels.npy` stores the selected Gaussian IDs as a binary
array in source vertex order. E319 uses the upstream SAM crop construction,
CLIP normalization and autoencoder architecture, with ViT-L SAM, batched
GPU mask overlap tests, and a gsplat feature fit on frozen geometry.
Its 61 training images are the union of
the 24 prompt-view names and 40 uniformly spaced training views. It
extracts masks automatically and queries the fitted field with `laptop`.
`gaussian_language.pt` stores the three learned scale levels in source
vertex order. Both runs record timings, the exact split, and per-view
foreground area and alpha coverage in `summary.json`. The TUM sequence
has no instance labels in this setup, so these overlays are qualitative.

## E320 TUM Desk point segmentation

Build the shared RGB point cloud from the 84 registered Kinect maps in
`datasets/tum/E226/replay_train_depth`. The preparation script checks the
original 499/72 split, backprojects every third pixel in each image axis,
fuses 12 mm voxels with at least two samples, and estimates local normals.
Use the FastGS environment and place InstantGS `src` and InfiniSplat
`python` on `PYTHONPATH` for COLMAP loading and SciPy.

```bash
python prepare_tum_desk_points.py "$ROOT/datasets/tum/E226" "$RUN"
python run_tum_desk_points.py "$RUN/desk_points.npz" "$ASSETS" ptv3 "$RUN/ptv3"
python run_tum_desk_points.py "$RUN/desk_points.npz" "$ASSETS" pointnet2 "$RUN/pointnet2" --device cuda
python run_tum_desk_points.py "$RUN/desk_points.npz" "$ASSETS" randla "$RUN/randla" --device cuda
python render_tum_desk_points.py "$RUN"
```

Use the verified PTv3 ScanNet checkpoint and the same local CPU package as
E317. Place `ptv3.pth` in `$ASSETS`. For PointNet++ use
[yanx27's implementation and Area 5 checkpoint](https://github.com/yanx27/Pointnet_Pointnet2_pytorch/tree/eb64fe0b4c24055559cea26299cb485dcb43d8dd)
inside `$ASSETS/Pointnet_Pointnet2_pytorch`. For RandLA-Net stage Open3D-ML's
standalone [network source](https://github.com/isl-org/Open3D-ML/blob/main/ml3d/torch/models/randlanet.py)
at `$ASSETS/randlanet_upstream.py` and the
[S3DIS weights](https://storage.googleapis.com/open3d-releases/model-zoo/randlanet_s3dis_202201071330utc.pth)
at `$ASSETS/randlanet_s3dis.pth`. Stage source and weights locally before
uploading. The runner uses the published torch layers with a standalone
SciPy KNN pipeline and the S3DIS config of five levels, 4 cm subsampling,
and raw RGB values. The Open3D-ML weights have SHA-256
`b0c5c8148d363c10b7fd33105df5e8b7efeecaa0674650c4761466a94e4d4c87`.
The predictions retain native category numbers for every common point.
The view renderer fixes visibility once for every method and maps related
categories to shared display colors. Desk has no pointwise annotations in
this experiment. The two displays are for qualitative comparison.

## E321 TUM Desk input and transfer audit

Run both S3DIS models on the same E320 Desk cloud and on the annotated
`Area_5/office_1` room from the [Stanford aligned release](https://cvg-data.inf.ethz.ch/s3dis/Stanford3dDataset_v1.2_Aligned_Version.zip).
For RandLA-Net also use `Area_3/office_1`. Concatenate the room's instance
annotation files into `coord` and `color` arrays and retain the class IDs
as `truth` in the NPZ. Use the runner with and without `--reference`.

```bash
python run_tum_desk_points.py "$ROOM" "$ASSETS" pointnet2 "$OUT/pointnet2-ref" --device cuda --reference
python run_tum_desk_points.py "$ROOM" "$ASSETS" randla "$OUT/randla-ref" --device cuda --reference
```

The flag uses three hard-label votes for PointNet++. For RandLA-Net it uses
spatial possibility sampling, smoothed scores and nearest-voxel label
reprojection in the standalone runner. On Area 5, keep points within 1.35 m
in XY from the median table coordinate and within 1.5 m of the room's minimum
height. Score the same retained points with and without the rest of the room
as input. Use classes present in the scored ground truth for the mean IoU.
For PTv3 use the Pointcept demo `sample1.npz`, its raw RGB, normals and
`segment20` labels with the same `scannet20` head as E320.

## E322 TUM Desk interactive laptop pose

Use the E318 binary labels, the exact E226 FastGS PLY, and the E320 NPZ
containing the held-out camera matrices. The PLY may be gzip-compressed.
Supply the E318 color captures for 000144 and 000184 and the original
000152 and 000192 color captures in a separate review directory.

```bash
cd scripts/object_update/desk_edit
python prepare.py "$SOURCE_PLY" "$E318/labels.npy" "$E320/desk_points.npz" \
    "$E318" "$REVIEW_IMAGES" "$PREPARED"
npm install
node build.mjs "$PREPARED" "$OUTPUT_HTML"
```

The preparation retains only E318 positives whose centers agree with both
laptop silhouettes. Static PLY rows are preserved, and the mobile centers
are rebased around the notebook pivot. The HTML embeds both arrays and the
renderer. Open it as a local file in a WebGL 2 browser. The two review views
were not used to filter membership. They check projected point leakage and
help distinguish what moves from reconstruction artifacts exposed at the
source location.

## E323 TUM Desk interactive pose on InstantGS

Use the original E226 split and the existing
`InstantGS-repro/runs/E226-final/point_cloud/iteration_1000/point_cloud.ply`.
With the E318 environment and unchanged prompts, train SAGA features for the
InstantGS vertices before preparing the editor.

```bash
python "$ADAPTERS/tum_desk_semantics.py" "$ROOT" saga "$RESULT" \
    --steps 2400 --ply "$INSTANTGS_PLY"
python prepare.py "$INSTANTGS_PLY" "$RESULT/labels.npy" "$E320/desk_points.npz" \
    "$RESULT" "$REVIEW_IMAGES" "$PREPARED" --backend InstantGS
node build.mjs "$PREPARED" "$OUTPUT_HTML"
```

The editor export expands InstantGS's signed SH bytes with the stored
per-block exponents to a standard float PLY before splitting the object.
Use the same selection silhouettes, review views, and controls as E322.

## E325 TUM Desk interactive pose with LangSplat

Use E319's three-scale language codes, autoencoder, and FastGS PLY together.
With E319's OpenCLIP environment, decode the codes in PLY order and query
`laptop` with the same four generic negatives. Keep a Gaussian as a
candidate if the query equals or exceeds the strongest negative in any
of the three scales (relevance 0.5).

```bash
python "$ADAPTERS/tum_langsplat_features.py" "$ROOT" "$E319" "$RESULT"
python prepare.py "$FASTGS_PLY" "$RESULT/labels.npy" "$E320/desk_points.npz" \
    "$E319" "$REVIEW_IMAGES" "$PREPARED" --method LangSplat --check-footprint
node build.mjs "$PREPARED" "$OUTPUT_HTML"
```

The two selection views use the same traced contours as E322. The
footprint check also projects each splat's covariance and keeps a candidate
if at least 75% of the sampled Gaussian support lies in the contour in
both views. Every rejected Gaussian remains in the fixed layer.
