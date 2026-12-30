# Held-out depth references for surface postprocessing

E086 measures existing metric maps on the 992 E057 test poses. It performs no optimization. Copy bench.py into the sibling SurfacePost project on the user-opened Naga instance. Keep the E057 cameras, E068 and E069 world maps, E069 memberships, original MID360 metadata, E034 trajectory and E060 deskewed scans in place.

```bash
base="$HOME/remotecode-bit"
root="$base/InfiniSplat-v2"
source "$base/InstantGS-repro/activate.sh"
export PYTHONPATH="$root:$root/python:$root/upstream/InfiniSplat_v2/src:$root/da3/src:$base/InstantGS-repro/src"
export TORCH_EXTENSIONS_DIR="$root/torch_extensions" TORCH_CUDA_ARCH_LIST=8.9
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$base/SurfacePost"
python bench.py
```

The script writes runs/E086/geometry.json, the LiDAR raster and three tensors of predicted depth, alpha and LiDAR depth. E072 selects contributing sources at the query pose. E069 and E068-global use all sources with conservative frustum culling. E068-global differs from the original nearest-submap E068 evaluation.

Report depth errors for coverage at alpha ≥ 0.85 alongside the fraction of all LiDAR returns covered and within 5% relative error. Camera and LiDAR share the SLAM trajectory, so this measures consistency. The timing excludes common scan preparation and final metric serialization. Do not tune on these held-out scans.

## Archived E087–E124 diagnostics

These experiments test the limits of heuristic sheet fitting and crease placement. There is no implementation of the proposed bidirectional surface covering solver here. Use a fresh working directory under the same parent, in the environment above with the E086 outputs under runs/E086. The scripts reuse fixed output names.

```bash
python project.py
python trial.py E110 hinge 150000 1100 photo --balance
python trial.py E111 flat 150000 1100 photo --balance
python trial.py E112 voxel 150000 1100 photo --balance
python trial.py E119 linked 150000 1100 photo --soft
python trial.py E120 linked 60000 1100 photo --soft
python trial.py E121 linked 150000 1100 teacher --soft
python edge_audit.py repeat_edges E110 E111 E112 E119 E120 E121
python synthetic.py
python synthetic.py --new
python synthetic.py --new --check
python long_edges.py
python long_edges.py --link
python long_edges.py --holdout
python long_edges.py --verified
```

- E087 projects the existing map to training rays using source membership and the original keyframe poses. This resampling pipeline cannot use a bare PLY as its only input. The photo target uses the original training images. The teacher target uses the source colours. Both use source depths.
- E088–E092 omit the additional visibility guard. E093–E097 use a hard guard, E099–E103 use soft scoring. E106–E109 check normal dispersion and test log depth moments. E110–E114 separate flat interiors from verified creases. E119–E121 add a shared line lattice. The trial summaries exclude E087 preparation. The output map.pt stores xyz, wxyz quaternion, scale, opacity and RGB, with fitted and locked flags. Render all rows globally without source selection.
- E098, E104 and E105 test controlled point sets with supplied noisy normals. E116–E118 and E124 check longer edges across cell boundaries. E123 was an intermediate run before the witness test changed. Its archived results use the earlier code. The current verified option reproduces the E124 protocol. CUDA reductions may change assignments.
- E115 and E122 measure depth discontinuities. A pair consists of two returns within six pixels whose depth gap exceeds 0.4 m and 20% of the nearer depth. Both must have alpha at least 0.85 and relative depth error below 10% to count as correct. This measures occlusion discontinuities, not physical crease labels.

## Fixed-budget surface compression with training LiDAR

Use the same environment above. Use fresh experiment IDs when rerunning. All 331 training views and their scans are separate from the 992 evaluation views and their scans. The SLAM trajectory is shared, so the geometry checks estimate sensor consistency. They have been inspected during development.

```bash
# Cached inputs. Skip both if running only the --cold commands.
python project.py
python evidence.py E136
python run_cover.py E126 150000
python run_cover.py E127 150000 --visual
python run_cover.py E128 150000 --mode mean
python run_cover.py E130 150000 --weight .85
python run_cover.py E131 150000 --weight .85 --disk
opts="--weight .85 --disk --patch .18"
python run_cover.py E132 150000 $opts
python run_cover.py E133 60000 $opts
python run_cover.py E137 150000 $opts --epsilon .025
python run_cover.py E138 60000 $opts --epsilon .025
python run_cover.py E140 150000 $opts --epsilon .025 --grid
python run_cover.py E141 150000 $opts --epsilon .015 --grid
python run_cover.py E142 60000 $opts --epsilon .015 --grid
full="--cold --weight 1.55 --disk --patch .18 --epsilon .015 --grid"
python run_cover.py E145 150000 $full
python run_cover.py E146 60000 $full
balanced="--cold --weight .85 --disk --patch .18 --epsilon .025 --grid"
python run_cover.py E149 150000 $balanced
python run_cover.py E150 60000 $balanced
python cover_audit.py E129 E126 E127 E128
python cover_audit.py E135 E130 E131 E132 E133 E137 E138
python plane_audit.py E139 E126 E127 E128 E130 E131 E132 E133 E137 E138
python plane_audit.py E143 E140 E141 E142
python cover_audit.py E144 E140 E141 E142
python plane_audit.py E147 E145 E146
python cover_audit.py E148 E145 E146
python plane_audit.py E151 E149 E150
python cover_audit.py E152 E149 E150
```

The input adapter projects the E069 map using the source memberships and calibrated training cameras. The solver consumes aligned colour, expected camera depth and alpha, photos, poses and intrinsics, plus optional metric training returns. It resamples observations into a new RGB splat map. It cannot compress an arbitrary PLY without the adapter. The visual control omits new LiDAR input but retains the original calibration. Cached runs originally using E125 can read the same depths in E136, which adds point positions. The cold option rebuilds both inputs in RAM. Timing starts after imports and CUDA initialization. build_s covers fusion, quantization and refinement. from_input_s adds input preparation. wall_s includes map export and evaluation through metrics computation, excluding separate audits. The starting map, SLAM and E086 probes are pre-existing.

The camera hit raster stores projected returns. Missing evidence leaves the source depth unchanged. Reprojection cannot establish per-beam free space. The solver estimates a front layer, samples weighted sites and reassigns them among nearby representatives with a tangent-plane distance penalty. Refinement uses RGB, opacity coverage and the second moment of log depth about each evidence depth. The optional block SSIM is a training surrogate. The original evaluator measures SSIM. No class, edge label or spatial quota enters training.

For resolved sensor planes the fitted centre and the 3-sigma normal radius share one tolerance in metres. The grid estimator uses the largest resolved cell from 0.12 to 0.96 m. This local bound applies only to the supporting infinite plane. It provides no finite-boundary or global Hausdorff guarantee. Other disks can rotate. Inspect details.anchored and the independent plane probes before interpreting depth gains.

plane_audit.py samples 100,000 held-out camera-visible-frustum returns before z-buffering and fits 32-neighbour planes. It checks the nearest centre with opacity over 0.1. extent_mm is the median absolute normal offset plus three projected standard deviations, evaluated jointly per probe. within50 requires both centre distance below 100 mm and normal extent below 50 mm. These tests do not establish uniformity along physical creases. Both audit scripts require the archived E119 and E120 controls.

From the monorepo root, run `python scripts/surface_post/audit_cover.py ../remotecode-bit/SurfacePost` on the downloaded CSV and JSON archive to verify frame identities, means, and depth counts against E072 and write cover.csv.

## Fixed-budget exchanges and continuous coverage

Keep the same data, training poses, test protocol and environment. Use unused IDs for new runs. E153–E187 are exploratory controls for E149 and E150. Training uses 1100 steps. Only the frozen K-row map is rendered for evaluation. During ranking the temporary renderer can contain 2K rows. The two candidate sets are drawn without replacement from unselected surface samples. Each new row uses the same training planes as the initial map. New entries receive fresh Adam moments and retain the optimizer's global step.

```bash
opts="--weight .85 --disk --patch .18 --epsilon .025 --grid"
run_map() { python run_cover.py "$@" $opts ; }
run_map E153 150000 --rounds 2
run_map E154 150000
run_map E155 150000 --rounds 2 --random
run_map E158 150000 --rounds 2 --retention .5
run_map E159 150000 --rounds 2 --retention .5 --fraction .10
joint="--rounds 2 --pricing mass"
run_map E160 150000 $joint
run_map E161 60000 $joint
run_map E164 150000 $joint --surface .1
run_map E165 60000 $joint --surface .1
run_map E168 150000 $joint --surface .1 --continuous
run_map E169 150000 --pricing mass --surface .1 --continuous
run_map E170 60000 $joint --surface .1 --continuous
full="$joint --cold --continuous"
run_map E173 150000 $full --surface .1 --footprint
run_map E174 60000 $full --surface .1 --footprint
run_map E178 150000 $full --surface .1
run_map E179 60000 $full --surface .1
run_map E183 150000 $full --surface .02 --footprint
run_map E184 60000 $full --surface .02 --footprint
python test_exchange.py
python plane_audit.py E156 E149 E153 E154 E155
python cover_audit.py E157 E149 E153 E154 E155
python plane_audit.py E162 E149 E150 E158 E159 E160 E161
python cover_audit.py E163 E149 E150 E158 E159 E160 E161
python plane_audit.py E166 E164 E165
python cover_audit.py E167 E164 E165
python plane_audit.py E171 E168 E169 E170
python cover_audit.py E172 E168 E169 E170
python plane_audit.py E175 E173 E174
python cover_audit.py E176 E173 E174
python footprint_audit.py E177 E149 E150 E153 E154 E155 E158 E159 E160 E161 E164 E165 E168 E169 E170 E173 E174
python plane_audit.py E180 E178 E179
python cover_audit.py E181 E178 E179
python footprint_audit.py E182 E178 E179
python plane_audit.py E185 E183 E184
python cover_audit.py E186 E183 E184
python footprint_audit.py E187 E183 E184
```

At 36% and 61% of training, alternate which half of the training views estimates marginal changes and which half evaluates the resulting batch. Both halves also take part in gradient optimization. Pricing by mass estimates eviction risk using the composited colour Jacobian in the probe render. The 1.16 multiplier spans the RGB clamp interval. This is a surrogate. Actual replacement changes occlusion and the objective includes other terms. Accept a proposed batch only if the complementary view loss plus the optional surface penalty decreases. Retry with up to two halvings. The random control randomizes admissions and retains the acceptance test, so its realized count can differ. The early random log's predicted gain was recorded before permuting candidates. Its measured losses and counts are valid.

Training surface witnesses come from training scans exclusively. A point takes the best affinity among eight neighbours. The gap between best and runner-up estimates the loss of removing its owner. A better proposed match gets the improvement. With --continuous, the same penalty also enters one in four gradient steps at four times its coefficient on 4096 sampled witnesses. Neighbour lists refresh at initialization and at both scheduled exchanges even in the no-exchange control. With --footprint the positional affinity uses peak Gaussian response along the witness normal, computed in whitened local coordinates. Otherwise it uses centre distance and clipped opacity. Both include a common normal-extent penalty. These are approximate coverage measures.

footprint_audit.py evaluates 33,727 held-out planes, using a separate float64 world covariance calculation and 32 neighbours. It measures whether any one Gaussian has peak opacity at least 0.5 on the plane normal and normal extent at most 25, 50 or 100 mm. This local test ignores occlusion by other surfaces. Always check the rendered depths and RGB as well. After downloading JSON and CSV files, verify the exchange archive from the repository root with `python scripts/surface_post/audit_cover.py ../remotecode-bit/SurfacePost --exchange`. The generated exchange.csv includes accepted exchange events, which can reuse the same slot in a later round.

## E188–E190 · Re-render audit of candidate edits to E069

Use the same Naga environment. This audit reads the original E069 world tensor, E087 training cameras and photos, and the training-time FAST-LIVO2 scans. It uses no source membership and produces no new map.

```bash
python edit_trial.py E188 --pairs 3 --crops 2
python edit_trial.py E189 --pairs 36 --crops 4
python audit_edits.py runs/E189 runs/E190
```

Sample paired adjacent keyframes along the trajectory. The crops are 24 by 24 pixels and use the original pinhole focal length. Each crop must have at least four compatible in-frame LiDAR returns in the shared surface interval. Local reference depths use the camera z coordinate of the selected return. The interval half-width is 0.04 m plus 2.5% of depth. The existing submap depth is used to gate questionable returns. This protocol selects nearby, mutually visible regions with reliable training observations. It is not a scene-wide sampling protocol.

Propose deletions and pair merges in front of, within, and behind the interval. A pair merge keeps one shape and centre and changes its peak opacity and colour. The prescribed edit is identical across estimators. Compute the derivative of local RGB residual, log-depth spread, and negative log surface-hit mass using one common sorted-opacity calculation. Compare with total composited contribution and an unoccluded maximum opacity footprint on the interval. For reference, re-render both the original and edited crop with gsplat. To recover the in-band compositing weight, subtract accumulated alpha through the lower depth bound from accumulated alpha through the upper bound. The second camera contributes only to verification. The 992 evaluation views are untouched.

The audit reports correlations for edit deltas above 1e-5, resamples entire frame pairs for uncertainty, and independently checks the lowest-scored quarter on every eligible proposal, including edits with no measurable validation effect. The joint ranking takes the worse of the RGB and interval ranks. Its outcome is exploratory. The timings exclude SLAM, initial map construction, and CUDA import. The diagnostic has no 60k or 150k map to evaluate.

## E191–E192 · Cumulative loss of E189 edits

From the same Naga environment, replay the E189 candidate archive.

```bash
python batch_trial.py runs/E189 runs/E191 --limit 5
python batch_trial.py runs/E189 runs/E192
```

The replay verifies the archived candidate sequence and checks one true single edit per crop on both cameras. Select edits with disjoint Gaussian rows according to the joint ranking or low visible contribution. The edits can still share projected support and interact through compositing. For batches of 2, 4, 8 or 12, `prefixes.csv` records the sum of single-edit losses and the true loss from applying the whole batch.

In `stops.csv`, compare first-order estimates, the sum of true single-edit losses, and a true batch check with recursive splitting on failure. Each rule applies two exploratory tolerances to the increase in mean RGB L1 and negative log first-hit mass from the original scoring crop. The second training camera is used only to verify the chosen set. The counts are local edit events. A Gaussian can appear in multiple crops. The script stores a summary and local loss records. It does not use the held-out evaluation frames or write a new map.

## E193–E198 · Multi-view replacement of a bounded region

Use the same Naga environment and archived E086, E087 and E136 inputs. Copy `region_trial.py`, `surface_region.py` and the shared `edge_audit.py` into SurfacePost. Evaluate the immutable E069 rows surrounding the parking stop in training frame 000387. The editable sphere is centered at the training LiDAR back-projection of pixel (104, 138), with a 1.40 m radius.

```bash
python region_trial.py E193 --prepare-only
python region_trial.py E196
python region_trial.py E197 --isolated-fit
python region_trial.py E198 --isolated-fit --max-checks 1024
```

E195 was the initial context-aware pilot. The two methods access the same eligible Gaussian rows within 14 cm of a training LiDAR witness. The pair control proposes nearby disjoint pairs and applies the E192 opacity and color rule. The sheet method uses a 40 cm spatial grid and up to three levels of splitting. Fit a single bounded ellipsoid to the distinct training witnesses in each proposed group. Derive color and peak opacity from the original rows. Each method verifies cumulative loss on all seven training views and splits rejected batches. An unusable sheet proposal can fall back to finer groups. The fit stage does not read the RGB or LiDAR test observations.

E196 verifies edits with the original outside-region Gaussians in the render. E197 and E198 verify the region in isolation using only training rays with an in-region LiDAR return. All three runs evaluate both modes with the same 10 held-out RGB views. Report standard RGB scores for the contextual crops, and report isolated RGB and depth errors only on the rays with held-out returns in the edited region. A rendered indicator channel measures the edit region's actual transmittance-weighted contribution in the contextual image. Geometry uses separate world probes from the held-out scans in frame-number interval 335–520. Nearby nonparallel plane pairs are a geometric proxy for a fold, even when both plane estimates are reliable.

`region.pt` stores the disjoint set of original IDs to replace. Each `pair.pt` or `sheet.pt` stores the complete replacement for those rows, including the retained rows and their original world IDs. To materialize a full static map, remove the entire ID set in `region.pt` from E069 and append the selected replacement tensor. There is no query-dependent source selection. Count the regional maps separately from the immutable context. Each run reports its full experiment wall time and the per-method total calculated from the measured method and shared setup stages. The postprocessing stage includes proposal, verification and the regional tensor write.

## E199–E201 · Instance boundary feedback on FastGS E038

Use the same Naga environment. This experiment reads the E038 FastGS PLY with its original LM cameras and SH3 appearance, E053 semantic labels in the original PLY row order, E052 two-car soft identities and manual held-out masks, and the FAST-LIVO2 E060 scans. The E052 car labels 1 and 2 map exactly to E053 IDs 257 and 258. The loader uses the existing ObjectUpdate adapter.

```bash
export PYTHONPATH="$base/ObjectUpdate:$base/FastGS/python:$PYTHONPATH"
python semantic_surface_trial.py E199 --prepare-only
python semantic_surface_trial.py E201
```

Transfer each scan into the LM world through its matched camera pose. Use the training car label envelopes to select the study region. Build one geometry-only replacement tree with the common training LiDAR witnesses. In the guarded branch, reject nodes joining multiple known E053 IDs with opacity ratio at least 0.55, then allow their original children as candidates. IDs 0 and 1 provide no positive boundary evidence. Both branches use the same 12 RGB fitting views, the same 52 training scans, the same cumulative losses and the same maximum 512 batch checks. Colour coefficients and evaluation semantics travel with the weighted source rows. Each method writes a complete FastGS-compatible PLY and a separate provenance file.

Render all 166 independent RGB test views. The six E052 masks score the two-car 3 px boundary F1, mask IoU, and class leakage in a 12 px neighbour band. For the paired depth diagnostic, match LiDAR pixels from opposite manual masks within 24 px. Count a pair as accurate when both alpha values reach 0.85 and both depths are within 5% of the matched scan returns. For the separate 25 mm world-space coverage check, estimate normals from all held-out E038 scans in frame-number range 323–563, then keep normals that match eroded manual-mask LiDAR points from exactly one side. If a side has no geometric support, its coverage is unavailable. Per-method total includes shared I/O and probes plus actual optimization, PLY serialization, test rendering and scoring. Precomputed semantic generation is outside that scope.

## E202–E205 · Composited edge spill and first-hit support

Use the E201 environment above. Add `spill_trial.py` alongside `semantic_surface_trial.py`, and keep the E201 geometry PLY and provenance. The replay pool comprises the 39 disjoint edits already accepted by the E201 geometry branch. All replay variants use its saved splats, the E038 original map and the same 12 fitting RGB and depth views.

```bash
python spill_trial.py E202 --audit-only
python spill_trial.py E203
python spill_trial.py E204 --edge-depth
python spill_trial.py E205 --audit-only --edge-depth
```

Training boundary views are the three E052 development masks, all from the E038 training split. The six E052 test masks are read only for diagnostics and post-freeze evaluation. Render both instance attributes with the common scene opacity and transmittance. On each side of a 12 px mask interface, limit positive increases in opposite-instance mass and decreases in same-instance mass relative to the original scene. Both limits are 0.0025 in mean mass, interpreted per view and side.

The joint mode also checks sparse LiDAR rays. Accumulate sorted splat weights from the gsplat tile lists in front of, inside, and behind the depth band around each return. Check the sum against gsplat's output alpha before the experiment. Per view, limit increased front mass and lost in-band mass to 0.005. With `--edge-depth`, also check measured depth jumps within seven pixels when either ray lands within 18 cm of a donor surface point. The thresholds and statistics operate on candidate support and observations rather than semantic class names. Depth-jump rays are an occlusion proxy.

The matched modes are unchanged geometry replay, omission of the mixed-ID groups, continuous spill verification, and joint spill/depth verification. A rejected batch is split recursively. An individual rejected edit is omitted. The audit-only modes render counterfactuals with one edit applied. They write `edits.csv` and optionally `depth-edits.csv`. Full modes record selected group IDs, render all 166 held-out RGB views, and write complete FastGS PLYs. The final implementation serializes all replay branches uniformly, including the geometry replay. The timing is for replay, verification, and PLY export from already available E201 proposals. It excludes the original map and semantic generation and E201 proposal construction.

## E206–E207 · Projected rays and two-sided support

Use the same environment and E201 replay archive. Copy `projected_edge_trial.py` and the shared `spill_trial.py`. The original 12 RGB fitting views and three training silhouettes stay fixed. The extended training scan scope contains those 12 and all other E038 training frames between 365 and 513. Test manifests and E204 geometry probes stay fixed.

```bash
python projected_edge_trial.py E206 --audit-only
python projected_edge_trial.py E207
```

For each training camera, project its deskewed scan into the camera and gather the front-to-back contribution of each edit's donor group on the original map and of its proposed splat on the full geometry replay. Keep LiDAR pixels on which either contributes at least 0.01. Attach both measurements of a neighbouring depth jump if either endpoint is in that footprint. The ray range and alpha are checked in the original camera and the replacement map. A candidate has two-sided support when it has at least two camera positions with measured near and far endpoints, separated by at least 0.20 m. This coverage criterion uses measured depth discontinuities, a proxy for visible edges.

Re-render each candidate independently at its selected pixels, retaining both added front mass and lost in-band mass. Full projected-ray checks constrain both general and near/far subsets. The edge-only contrast uses the stricter observation requirement and evaluates the near and far subsets only. Retained edits still pass the E201 RGB/depth, E204 continuous silhouette, and cumulative projected-ray checks. The 0.005 mass tolerance is unchanged. Each main result writes a complete FastGS PLY. The audit writes per-edit, per-view support and errors. The fit and test times include explicitly measured stages. Map construction, E201 proposal generation, and existing semantic training precede this replay.

## E208 · Local coplanar refits

Keep the E207 run archive and the same input and software environment. Run the refit from SurfacePost.

```bash
python projected_edge_trial.py E207-edge-check --mode window_edges
python edge_refit_trial.py E208
```

Reconsider the E207 parent edits that had two-sided support and exceeded the edge-ray loss tolerance. Back-project their candidate-specific training rays into the map frame and voxel-deduplicate the observations. Form disjoint nearby pairs only where both donors have a locally planar neighbourhood and their estimated tangent planes agree. For each pair, flatten the higher-weight donor's ellipsoid onto the supported tangent plane and transfer the combined opacity, colour coefficients, and semantic attributes. The two previously accepted edits enter the same replay alongside the new proposals.

Recompute actual projected support for every replacement. Apply the same multi-view coverage rule, 0.005 near/far mass tolerance, RGB/depth fit, and silhouette checks as E207. The 166 test images and the E204 depth probes are scored after the replacement set has been fixed. `summary.json` gives original group IDs, donor IDs, dispositions, and measured stage durations. `window_edges.ply` contains the complete map. The proposal duration includes rebuilding the original candidates' projected footprints from the existing scans.

## E307 · Surface evidence from disjoint training windows

Stage the tracked scripts in SurfacePost, including the updated `surface.py`. Reuse E087 projected source rays, E136 projected training hits, and the E057 split. The geometry audit also uses archived E086 depth, E178/E179 test renders and maps, and the MID360 deskewed scans used by `plane_audit.py`.

```bash
base="$HOME/remotecode-bit"
project="$base/InfiniSplat-v2"
source "$base/InstantGS-repro/activate.sh"
export PYTHONPATH="$base/SurfacePost:$project:$project/python:$project/upstream/InfiniSplat_v2/src:$project/da3/src:$base/InstantGS-repro/src"
export TORCH_EXTENSIONS_DIR="$project/torch_extensions" TORCH_CUDA_ARCH_LIST=8.9
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$base/SurfacePost"
python adaptive_surface_cells.py E307-warm
python audit_adaptive_cells.py E307-warm
```

Use a fresh run ID. The adaptive arm builds a new map from visible source samples. It subdivides cells until cross-window support passes, the measured image footprint sets the finest meaningful resolution, or the minimum cell size is reached. The report distinguishes confirmed, contradicted, and unresolved cells. The matched arm uses the previous quantizer at the count selected by the adaptive arm. Both maps receive the same 1,100 RGB refinement steps and are rendered as single maps. Report construction plus refinement, test elapsed time, and preparation separately. Shared audit data are used after both maps are fixed. Report six-way common depth errors together with each map's own coverage and world-space plane probe coverage.
