"""Test whether composited visibility predicts which LiDAR-normal shifts are safe."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from plyfile import PlyData, PlyElement
import torch

from fit_mid360_visible_merges import camera_parameters, color, visible
from merge_mid360_surfaces import aligned, estimate_planes
from score_mid360_lidar import read_split, write_json
from score_tum_rgbd import load_cloud, tensor
from train_mid360_ray_window import matrix_from_scene


def shifted(scene, prefix, displacement, fraction):
    moved = scene["means"][prefix:] + fraction[:, None] * displacement
    return {**scene, "means": torch.cat((scene["means"][:prefix], moved))}


def directional_risk(scene, prefix, displacement, degree, cameras, names):
    """Estimate diagonal RGB and unedited-coverage Jacobian energies with VJPs."""
    background = tensor(np.arange(len(scene["means"])) < prefix)[:, None]
    device = displacement.device
    generator = torch.Generator(device=device).manual_seed(304)
    energy = torch.zeros(len(displacement), device=device)
    for name in names:
        camera = cameras[name]
        for location in (0., .5):
            fraction = torch.full_like(energy, location, requires_grad=True)
            model = shifted(scene, prefix, displacement, fraction)
            rgb = color(model, degree, camera)
            background_cover = visible(model, background, camera)
            observed = torch.cat((rgb, background_cover[..., None]), dim=-1)
            for probe in range(2):
                signs = torch.empty_like(observed).bernoulli_(.5, generator=generator).mul_(2).sub_(1)
                shift_gradient, = torch.autograd.grad((observed * signs).sum(), fraction,
                                                      retain_graph=probe == 0)
                energy += shift_gradient.square()
    return (energy / (4 * len(names))).detach().cpu().numpy()


def measured_curve(names, rays, center, displacement, normal):
    points, scans = [], []
    for scan, name in enumerate(names):
        with np.load(rays / (name + ".npz")) as record:
            points.append(record["endpoint"])
        scans.append(np.full(len(points[-1]), scan, dtype=np.int32))
    origin, observed_normal, _, supported = estimate_planes(center, np.concatenate(points), np.concatenate(scans))
    distance = np.einsum("ni,ni->n", center - origin, observed_normal)
    slope = np.einsum("ni,ni->n", displacement, observed_normal)
    active = supported & aligned(normal, observed_normal) & (distance * slope < 0)
    linear = np.where(active, -distance * slope, 0.)
    curvature = slope**2
    maximum = np.divide(linear, curvature, out=np.zeros_like(linear), where=active).clip(0., 1.)
    return active, linear, curvature, maximum


def solve_step(linear, curvature, length, maximum, budget):
    # Bisection on the multiplier for a fixed total physical displacement.
    selected = maximum > 0
    q = np.zeros_like(maximum)
    a, h, side, cap = (x[selected] for x in (linear, curvature, length, maximum))
    lower = np.min((a - h * cap) / side)
    upper = np.max(a / side)
    for _ in range(48):
        middle = (lower + upper) / 2
        part = ((a - middle * side) / h).clip(0., cap)
        if np.dot(part, side) > budget:
            lower = middle
        else:
            upper = middle
    q[selected] = part
    if not np.isclose(np.dot(q, length), budget, rtol=1e-7):
        raise ValueError("Failed to match the physical step budget")
    return q


def permute_steps(step, maximum, linear, seed):
    """Shuffle exact meter displacements among similarly supported candidates."""
    eligible = np.flatnonzero(maximum > 0)
    # Interleave strata of similar local point-to-plane gain and maximum step.
    # Each exchange still has to satisfy both candidates' distance limits.
    benefit = np.argsort(linear[eligible], kind="stable")
    strata = [band[np.argsort(maximum[band], kind="stable")]
              for band in np.array_split(eligible[benefit], 6)]
    rng = np.random.default_rng(seed)
    result = step.copy()
    for band in strata:
        for bucket in np.array_split(band, max(1, len(band) // 48)):
            for _ in range(8):
                order = rng.permutation(bucket)
                left, right = order[:len(order)//2], order[len(order)//2:2*(len(order)//2)]
                valid = (result[left] <= maximum[right]) & (result[right] <= maximum[left])
                left, right = left[valid], right[valid]
                result[left], result[right] = result[right], result[left]
    if not np.array_equal(np.sort(step), np.sort(result)) or (result > maximum + 1e-10).any():
        raise ValueError("Shuffle broke the step budgets")
    return result


def export_center_steps(moment_path, output, prefix, center, displacement, arms, manifest):
    reference = PlyData.read(moment_path)["vertex"].data
    times = {}
    for key, fraction in arms.items():
        began = perf_counter()
        records = reference.copy()
        positions = center + fraction[:, None] * displacement
        for dim, field in enumerate(("x", "y", "z")):
            records[field][prefix:] = positions[:, dim]
        path = output / f"{key}.ply"
        PlyData([PlyElement.describe(records, "vertex")]).write(path)
        manifest[key] = str(path)
        times[key] = perf_counter() - began
    return times


@torch.no_grad()
def transfer_audit(scene, prefix, displacement, degree, cameras, names, arms):
    background = tensor(np.arange(len(scene["means"])) < prefix)[:, None]
    models = {key: shifted(scene, prefix, displacement, tensor(value)) for key, value in arms.items()}
    start = perf_counter()
    total = {key: torch.zeros(3, device=displacement.device) for key in models}
    for name in names:
        camera = cameras[name]
        before_rgb = color(scene, degree, camera)
        before_background = visible(scene, background, camera)
        for key, model in models.items():
            delta_rgb = color(model, degree, camera) - before_rgb
            delta_cover = visible(model, background, camera) - before_background
            total[key] += torch.stack((delta_rgb.square().mean(), delta_cover.abs().mean(),
                                       (delta_cover.abs() > .05).float().mean()))
    values = {key: dict(zip(("rgb_mse_vs_moment", "mean_unedited_coverage_change",
                            "fraction_coverage_change_over_005"), (value / len(names)).tolist(), strict=True))
              for key, value in total.items()}
    return dict(frames=names, seconds=perf_counter()-start, variants=values)


def run(args):
    start = perf_counter()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    train, test = read_split(args.packets)
    fit_frames, audit_frames = json.loads(args.fold_manifest.read_text())["frames_by_fold"]
    if set(fit_frames) & set(audit_frames) or set(fit_frames) | set(audit_frames) != set(train):
        raise ValueError("Invalid fixed training folds")
    fit_views, audit_views = fit_frames[::5], audit_frames[::5]
    cameras = camera_parameters(args.cameras, fit_views + audit_views)
    scene, degree = load_cloud(args.moment)
    projected, _ = load_cloud(args.projected)
    if len(scene["means"]) != len(projected["means"]):
        raise ValueError("Nonmatching merge maps")
    with np.load(args.pairs) as support:
        pairs = support["groups"]
    prefix = len(scene["means"]) - len(pairs)
    if prefix <= 0 or not torch.equal(scene["means"][:prefix], projected["means"][:prefix]):
        raise ValueError("Expected unedited splats in the same order")
    center = scene["means"][prefix:].cpu().numpy().astype(np.float64)
    displacement = (projected["means"][prefix:] - scene["means"][prefix:]).detach()
    length = np.linalg.norm(displacement.cpu().numpy().astype(np.float64), axis=1)
    normal = matrix_from_scene(projected)[prefix:, :, 2]
    active, linear, curvature, cap = measured_curve(fit_frames, args.rays, center,
                                                   displacement.cpu().numpy(), normal)
    prep = perf_counter() - start
    began = perf_counter()
    risk = directional_risk(scene, prefix, displacement, degree, cameras, fit_views).astype(np.float64)
    if not np.isfinite(risk).all() or not np.any(active & (risk > 0)):
        raise ValueError("No finite directional camera risk on measured candidates")
    risk_seconds = perf_counter() - began
    began = perf_counter()
    # Match the typical geometric and optical curvature, then match total meters.
    scale = np.median(curvature[active]) / np.median(risk[active & (risk > 0)])
    target = .5 * np.dot(length, cap)
    even = .5 * cap
    geometry = solve_step(linear, curvature, length, cap, target)
    optical = solve_step(linear, curvature + scale*risk, length, cap, target)
    optical_steps = optical * length
    # The same physical displacements (in meters) are reused in two shuffled controls.
    arms = {"even": even, "geometry": geometry, "adaptive": optical}
    for seed in (304, 305):
        permuted = permute_steps(optical_steps, cap * length, linear, seed)
        arms[f"shuffle{seed}"] = np.divide(permuted, length, out=np.zeros_like(length), where=length > 0)
    solve_seconds = perf_counter() - began
    manifest = dict(input=str(args.reference), moment=str(args.moment), center=str(args.center))
    export_seconds = export_center_steps(args.moment, args.output, prefix, center,
                                         displacement.cpu().numpy(), arms, manifest)
    build_seconds = perf_counter() - start
    metrics = transfer_audit(scene, prefix, displacement, degree, cameras, audit_views,
                             {**arms, "center": np.ones(len(pairs))})
    detail = {key: dict(meters=float(np.dot(fraction, length)), moved=int((fraction > 1e-6).sum()),
                        median_fraction=float(np.median(fraction)),
                        predicted_squared_plane_gain_m2=float((2*linear*fraction - curvature*fraction**2).sum()),
                        expected_optical_energy=float(np.dot(risk, fraction**2)),
                        exact_step_reassigned=int(np.count_nonzero(np.abs(fraction - optical) > 1e-6)))
              for key, fraction in arms.items()}
    write_json(args.output / "manifest.json", manifest)
    np.savez(args.output / "steps.npz", pairs=pairs, length=length, active=active, risk=risk, linear=linear,
             curvature=curvature, maximum=cap, **arms)
    write_json(args.output / "steps.json", dict(train=len(train), test=len(test), fitted_views=fit_views,
               geometry_frames=len(fit_frames), pairs=len(pairs), eligible=int(active.sum()),
               original_count=len(scene["means"])+len(pairs), final_count=len(scene["means"]),
               target_meters=float(target), total_full_shift_meters=float(length.sum()),
               risk_scale=float(scale), prep_seconds=prep, risk_seconds=risk_seconds,
               selection_seconds=solve_seconds, export_seconds=export_seconds,
               generation_wall_seconds=build_seconds, arms=detail, transfer=metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "moment", "projected", "center", "pairs", "fold_manifest",
                "packets", "cameras", "rays", "output"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
