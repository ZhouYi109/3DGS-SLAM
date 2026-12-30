"""Estimate and optimize directional geometric gains on measured MID360 rays."""

import argparse
import ctypes
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import torch

from fit_mid360_visible_merges import camera_parameters
from score_mid360_lidar import read_split, write_json
from score_mid360_native_rays import gaussian_tables, renderer
from score_tum_rgbd import load_cloud, tensor
from select_mid360_normal_steps import export_center_steps, transfer_audit
from train_mid360_ray_window import matrix_from_scene, read_rays


HUBER_DELTA = .05
LOCAL_RADIUS = .12


def native_linearizer(library):
    lib = ctypes.CDLL(str(library.resolve()))
    matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    offsets_ptr = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
    indices_ptr = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    values_ptr = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    make = lib.make_native_depth_jacobian
    make.argtypes = [matrix, matrix, ctypes.c_int, matrix, ctypes.c_int, ctypes.c_int,
                     matrix, matrix, offsets_ptr]
    make.restype = ctypes.c_void_p
    take = lib.take_native_depth_jacobian
    take.argtypes = [ctypes.c_void_p, offsets_ptr, indices_ptr, values_ptr]
    take.restype = None

    def evaluate(model, rays, displacement):
        center, scales, rotation, alpha = model
        params, bounds = gaussian_tables(center, scales, rotation, alpha)
        offsets = np.empty(len(rays)+1, dtype=np.int64)
        coverage_and_depth = np.empty((len(rays), 2), dtype=np.float64)
        prefix = len(center)-len(displacement)
        handle = make(params, bounds, len(center), rays, len(rays), prefix, displacement,
                      coverage_and_depth, offsets)
        indices = np.empty(offsets[-1], dtype=np.int32)
        values = np.empty(offsets[-1], dtype=np.float32)
        take(handle, offsets, indices, values)
        rows = np.repeat(np.arange(len(rays), dtype=np.int32), np.diff(offsets))
        return coverage_and_depth, rows, indices, values

    return evaluate


def validate_linearizer(linearizer, render):
    center = np.array([[.12, 0., 3.], [.10, 0., 5.], [0., 0., 8.]])
    scales = np.full((3, 3), .25)
    rotation = np.broadcast_to(np.eye(3), (3, 3, 3))
    alpha = np.array([.6, .5, .9])
    rays = np.array([[0., 0., 0., 0., 0., 1.], [.14, 0., 0., 0., 0., 1.]])
    displacement = np.array([[.05, .02, .03], [.07, -.01, -.1]])
    base, row, index, j = linearizer((center, scales, rotation, alpha), rays, displacement)
    np.testing.assert_allclose(base, render(center, scales, rotation, alpha, rays)[:, :2], atol=1e-12)
    analytical = np.zeros((len(rays), len(displacement)))
    analytical[row, index] = j
    numerical = []
    eps = 1e-4
    for k, step in enumerate(displacement, 1):
        minus, plus = center.copy(), center.copy()
        minus[k] -= eps*step
        plus[k] += eps*step
        lower = render(minus, scales, rotation, alpha, rays)[:, 1]
        upper = render(plus, scales, rotation, alpha, rays)[:, 1]
        numerical.append((upper-lower)/(2*eps))
    np.testing.assert_allclose(analytical, np.column_stack(numerical), rtol=2e-6, atol=1e-7)
    return float(np.max(np.abs(analytical-np.column_stack(numerical))))


def folded_rays(frames, directory, support, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for name in frames:
        rays = read_rays(directory / (name + ".npz"))
        take = rng.choice(len(rays), min(192, len(rays)), replace=False)
        samples.append(rays[take])
    rays = np.concatenate(samples)
    endpoint = rays[:, :3] + rays[:, 3:6]*rays[:, 6, None]
    distance, _ = support.query(endpoint, distance_upper_bound=LOCAL_RADIUS, workers=6)
    near = rays[np.isfinite(distance)]
    return np.ascontiguousarray(near[:, :6]), near[:, 6].copy(), len(rays)


class RangeLoss:
    def __init__(self, rendered, rows, indices, values, ranges, count):
        covered = (rendered[:, 0] >= .5) & np.isfinite(rendered[:, 1])
        self.rows = torch.as_tensor(np.cumsum(covered)[rows]-1, device="cuda", dtype=torch.long)
        self.indices = torch.as_tensor(indices, device="cuda", dtype=torch.long)
        self.values = tensor(values)
        self.residual = tensor(rendered[covered, 1]-ranges[covered])
        self.count = count
        ray_mass = torch.zeros_like(self.residual).index_add_(0, self.rows, self.values.abs())
        self.majorizer = self.accumulate(self.values.abs()*ray_mass[self.rows]) / HUBER_DELTA
        self.curvature = self.accumulate(self.values.square()) / HUBER_DELTA

    def accumulate(self, weight):
        return self.values.new_zeros(self.count).index_add_(0, self.indices, weight)

    def residual_at(self, x):
        change = torch.zeros_like(self.residual).index_add_(0, self.rows, self.values*x[self.indices])
        return self.residual + change

    def gradient(self, x):
        normalized = (self.residual_at(x) / HUBER_DELTA).clamp(-1, 1)
        return self.accumulate(self.values*normalized[self.rows])

    def objective(self, x, risk):
        absolute = self.residual_at(x).abs()
        clipped = absolute.clamp_max(HUBER_DELTA)
        rho = .5*clipped.square()/HUBER_DELTA + absolute-clipped
        return rho.sum() + .5*torch.dot(risk, x.square())


def project_budget(x, inverse, length, cap, target):
    original_type = x.dtype
    x, inverse, length, cap = (v.double() for v in (x, inverse, length, cap))
    direction = length*inverse
    active = cap > 0
    base, ceiling = (x-cap)/direction.clamp_min(1e-20), x/direction.clamp_min(1e-20)
    lo, hi = base.masked_fill(~active, torch.inf).min(), ceiling.masked_fill(~active, -torch.inf).max()
    # All scalar bounds live on the GPU through the projection.
    for _ in range(42):
        middle = (lo+hi)/2
        candidate = torch.minimum((x-middle*direction).clamp_min(0.), cap)
        overshoot = torch.dot(candidate, length) > target
        lo = torch.where(overshoot, middle, lo)
        hi = torch.where(overshoot, hi, middle)
    return torch.minimum((x-((lo+hi)/2)*direction).clamp_min(0.), cap).to(original_type)


def optimize(loss, risk, length, cap, initial, target, steps):
    bound = loss.majorizer+risk
    measured = (cap > 0) & (loss.curvature > 0)
    floor = bound[measured].median()*1e-3
    inverse = bound[measured].clamp_min(floor).reciprocal()
    known_length, known_cap = length[measured], cap[measured]
    known_target = target-float(torch.dot(initial[~measured], length[~measured]))
    current = initial[measured]
    search = initial
    reports = []
    for iteration in range(steps):
        step = (loss.gradient(search) + risk*search)[measured]
        updated = project_budget(search[measured]-step*inverse, inverse, known_length, known_cap, known_target)
        search = initial.clone()
        search[measured] = updated + iteration/(iteration+3.)*(updated-current)
        current = updated
        if iteration % 10 == 0 or iteration+1 == steps:
            accepted = initial.clone()
            accepted[measured] = current
            reports.append((iteration+1, float(loss.objective(accepted, risk))))
    distance = float(torch.dot(accepted, length))
    if not torch.isfinite(accepted).all() or abs(distance-target) > 1e-3:
        raise ValueError(f"Native ray solver achieved {distance:.6g} m against {target:.6g} m")
    return accepted.cpu().numpy(), reports


def match_optical_budget(loss, optical, scale, length, cap, original, target, steps):
    budget = float(torch.dot(optical, original.square()))
    best = original.cpu().numpy()
    best_loss = float(loss.objective(original, torch.zeros_like(optical)))
    trials = []

    def try_penalty(multiplier):
        nonlocal best, best_loss
        candidate, history = optimize(loss, optical*(multiplier*scale), length, cap, original, target, steps)
        t = tensor(candidate)
        optical_cost = float(torch.dot(optical, t.square()))
        geometric_cost = float(loss.objective(t, torch.zeros_like(optical)))
        feasible = optical_cost <= budget*1.0001
        if feasible and geometric_cost < best_loss:
            best, best_loss = candidate, geometric_cost
        trials.append(dict(multiplier=multiplier, optical_cost=optical_cost, geometric_cost=geometric_cost,
                           feasible=feasible, inner_trace=history))
        return feasible

    # The saved E304 map is feasible by construction. Search the dual weight
    # and retain the best feasible iterate even if the finite inner solves
    # make the observed cost curve slightly nonmonotonic.
    low, high = 0., 1.
    if not try_penalty(low):
        for _ in range(12):
            if try_penalty(high):
                for _ in range(10):
                    middle = (low+high)/2
                    if try_penalty(middle):
                        high = middle
                    else:
                        low = middle
                break
            low, high = high, high*2
    return best, dict(budget=budget, achieved=float(torch.dot(optical, tensor(best).square())),
                      geometric_cost=best_loss, trials=trials)


def transfer(linearizer, exact, model, displacement, beam, ranges, controls, old, prefix):
    start = perf_counter()
    before, rows, index, values = linearizer(model, beam, displacement)
    center, *shape = model
    coverage = (before[:, 0] >= .5) & np.isfinite(before[:, 1])
    actual = {}
    for key, fraction in controls.items():
        moved = center.copy()
        moved[prefix:] += fraction[:, None]*displacement
        scored = exact(moved, *shape, beam)
        coverage &= (scored[:, 0] >= .5) & np.isfinite(scored[:, 1])
        actual[key] = scored[:, 1].copy()
    if not coverage.any() or not np.any(coverage[rows]):
        raise ValueError("No common ray support in the independent training fold")
    residual = before[coverage, 1]-ranges[coverage]
    report = {}
    for key, fraction in controls.items():
        change = np.bincount(rows, weights=values*fraction[index], minlength=len(ranges))[coverage]
        error = actual[key][coverage]-ranges[coverage]
        report[key] = dict(
            actual_mae_m=float(np.abs(error).mean()), predicted_mae_m=float(np.abs(residual+change).mean()),
            depth_shift_model_rmse_m=float(np.sqrt(np.mean((error-residual-change)**2))),
        )
        if key in old:
            report[key]["plane_gain_m2"] = float((2*old["linear"]*fraction-old["curvature"]*fraction**2).sum())
    old_names = list(old["controls"])
    truth = [report[key]["actual_mae_m"] for key in old_names]
    estimate = [report[key]["predicted_mae_m"] for key in old_names]
    plane = [-report[key]["plane_gain_m2"] for key in old_names]
    return dict(seconds=perf_counter()-start, common=int(coverage.sum()), ray_candidates=len(ranges),
                derivatives=len(values), baseline_mae_m=float(np.abs(residual).mean()),
                e304_order=dict(keys=old_names, ray_spearman=float(spearmanr(truth, estimate).statistic),
                                plane_spearman=float(spearmanr(truth, plane).statistic)), variants=report)


def run(args):
    start = perf_counter()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    train, test = read_split(args.packets)
    a, b = json.loads(args.fold_manifest.read_text())["frames_by_fold"]
    if set(a) & set(b) or set(a) | set(b) != set(train):
        raise ValueError("Invalid fixed training folds")
    previous = json.loads((args.e304 / "steps.json").read_text())
    manifest = json.loads((args.e304 / "manifest.json").read_text())
    moment = Path(manifest["moment"])
    with np.load(args.e304 / "steps.npz") as data:
        old = {key: data[key] for key in data.files}
    controls = {key: old[key] for key in ("even", "geometry", "adaptive", "shuffle304", "shuffle305")}
    old["controls"] = controls.copy()
    with np.load(args.pairs) as data:
        if not np.array_equal(old["pairs"], data["groups"]):
            raise ValueError("Pair membership changed")
        support = cKDTree(data["xyz"])
    scene, degree = load_cloud(moment)
    projected, _ = load_cloud(args.projected)
    center, scales, alpha = [scene[k].cpu().numpy().astype(np.float64)
                             for k in ("means", "scales", "opacities")]
    model = (center, scales, matrix_from_scene(scene), alpha)
    prefix = len(center)-len(old["length"])
    displacement = (projected["means"][prefix:]-scene["means"][prefix:]).cpu().numpy().astype(np.float64)
    np.testing.assert_allclose(np.linalg.norm(displacement, axis=1), old["length"], atol=1e-9)
    beam, ranges, raw_samples = folded_rays(a, args.rays, support, 305)
    exact = renderer(args.library)
    linearizer = native_linearizer(args.library)
    numerical_error = validate_linearizer(linearizer, exact)
    preparation = perf_counter()-start
    phase = perf_counter()
    rendered, rows, indices, values = linearizer(model, beam, displacement)
    loss = RangeLoss(rendered, rows, indices, values, ranges, len(displacement))
    length, cap, optical, initial = (tensor(old[key]) for key in ("length", "maximum", "risk", "adaptive"))
    confirmed = (loss.curvature > 0) & (cap > 0) & (optical > 0)
    if not bool(confirmed.any()) or not len(loss.residual):
        raise ValueError("No shared active support between camera and measured rays")
    gain_scale = loss.curvature[confirmed].median() / optical[confirmed].median()
    torch.cuda.synchronize()
    indexing = perf_counter()-phase
    arms, history, solver = {}, {}, {}
    target = previous["target_meters"]
    if args.e305 is not None:
        with np.load(args.e305 / "steps.npz") as data:
            controls.update({key: data[key] for key in ("ray_geometry", "ray_adaptive")})
        manifest.update(json.loads((args.e305 / "manifest.json").read_text()))
        began = perf_counter()
        step, record = match_optical_budget(loss, optical, gain_scale, length, cap, initial, target, args.steps)
        arms["ray_cap"], history["ray_cap"] = step, record
        solver["ray_cap"] = perf_counter()-began
    else:
        for key, risk in (("ray_geometry", torch.zeros_like(optical)), ("ray_adaptive", optical*gain_scale)):
            began = perf_counter()
            step, curve = optimize(loss, risk, length, cap, initial, target, args.steps)
            arms[key], history[key] = step, curve
            solver[key] = perf_counter()-began
    names = ["input", "moment", "geometry", "adaptive", "shuffle304", "shuffle305"]
    if args.e305 is not None:
        names.extend(("ray_geometry", "ray_adaptive"))
    manifest = {key: manifest[key] for key in names}
    export = export_center_steps(moment, args.output, prefix, center[prefix:], displacement, arms, manifest)
    wall = perf_counter()-start
    began = perf_counter()
    audit_beam, audit_ranges, audit_samples = folded_rays(b, args.rays, support, 306)
    audit = transfer(linearizer, exact, model, displacement, audit_beam, audit_ranges,
                     {**controls, **arms}, old, prefix)
    audit["sampling_seconds"] = perf_counter()-began-audit["seconds"]
    audit["raw_samples"] = audit_samples
    if args.cameras is not None:
        view_names = b[::5]
        optical_transfer = transfer_audit(scene, prefix, tensor(displacement), degree,
                                          camera_parameters(args.cameras, view_names), view_names,
                                          {**controls, **arms})
        for key, record in optical_transfer["variants"].items():
            steps = (controls | arms)[key]
            record["predicted_optical_energy"] = float(np.dot(old["risk"], steps**2))
        write_json(args.output / "optical-audit.json", optical_transfer)
    write_json(args.output / "manifest.json", manifest)
    np.savez(args.output / "steps.npz", **arms)
    write_json(args.output / "range_steps.json", dict(train=len(train), test=len(test), pairs=len(displacement),
               raw_samples=raw_samples, local_train_rays=len(beam), covered_train_rays=len(loss.residual),
               jacobian_entries=len(values), cameras_from_e304=len(previous["fitted_views"]),
               train_frames=a, audit_frames=b, numeric_gradient_max_error=numerical_error,
               confirmed_pairs=int(confirmed.sum()), meters={k:float(np.dot(v, old["length"])) for k,v in arms.items()},
               risk_scale=float(gain_scale), solver=solver, objective=history, prep_seconds=preparation,
               linearization_seconds=indexing, export_seconds=export, generation_wall_seconds=wall, transfer=audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("e304", "projected", "pairs", "fold_manifest", "packets", "rays", "library", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--e305", type=Path, help="Use E305 controls and match the saved E304 optical budget")
    parser.add_argument("--cameras", type=Path, help="Run the same fold-B optical audit as E304")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    run(args)
