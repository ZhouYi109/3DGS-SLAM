"""Refit fixed MID360 merges against the original camera-visible donor contribution."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from gsplat import rasterization
import numpy as np
from plyfile import PlyData
import torch
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary

from merge_mid360_surfaces import as_ply, local_update
from score_mid360_lidar import read_split, write_json
from score_tum_rgbd import load_cloud, tensor
from train_mid360_ray_window import matrix_from_scene


def camera_parameters(directory, names):
    directory = directory / "sparse/0"
    poses = {p.name: p for p in read_extrinsics_binary(str(directory / "images_fast.bin")).values()}
    intr, = read_intrinsics_binary(str(directory / "cameras.bin")).values()
    fx, fy, cx, cy = intr.params
    # Use the native pixel footprint so filtering and opacity match the evaluator.
    k = tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    views = {}
    for name in names:
        pose = poses[name]
        view = np.eye(4)
        view[:3, :3] = qvec2rotmat(pose.qvec)
        view[:3, 3] = pose.tvec
        views[name] = dict(viewmats=tensor(view)[None], Ks=k, width=intr.width,
                           height=intr.height, packed=True, eps2d=.3)
    return views


def visible(scene, selected, camera):
    # The binary feature is alpha-composited against the whole scene. The result
    # is sum(T_i * alpha_i) over the edited splats, including actual occluders.
    return rasterization(**{**scene, "colors": selected}, **camera)[0][0, ..., 0]


def color(scene, degree, camera):
    return rasterization(**scene, sh_degree=degree, **camera)[0][0]


def updated_scene(base, initial, prefix, delta):
    xyz, scales, _, alpha = local_update(initial, delta, shape=True)
    half_angle = .5 * delta[:, 4]
    z_rotation = torch.stack((half_angle.cos(), torch.zeros_like(half_angle),
                              torch.zeros_like(half_angle), half_angle.sin()), dim=1)
    w, v = base["quats"][prefix:, :1], base["quats"][prefix:, 1:]
    rw, rv = z_rotation[:, :1], z_rotation[:, 1:]
    q = torch.cat((w * rw - (v * rv).sum(1, keepdim=True),
                   w * rv + rw * v + torch.linalg.cross(v, rv)), dim=1)
    return {**base, **{key: torch.cat((base[key][:prefix], value))
                      for key, value in (("means", xyz), ("scales", scales),
                                         ("quats", q), ("opacities", alpha))}}


def fit(base, initial, prefix, degree, selected, views, cache, steps, coverage_weight):
    start = perf_counter()
    delta = torch.nn.Parameter(tensor(np.zeros((len(selected) - prefix, 6))))
    limits = tensor([.04, .04, .55, .55, .6, 1.8])
    optimizer = torch.optim.Adam([delta], lr=.012, fused=True)
    losses = []
    for _ in range(steps):
        loss_sum = torch.zeros(2, device=delta.device)
        for name, (rgb, cover, mask) in cache.items():
            optimizer.zero_grad(set_to_none=True)
            scene = updated_scene(base, initial, prefix, delta)
            rgb_error = (color(scene, degree, views[name]) - rgb).abs().mean(-1)
            photo_loss = (mask * rgb_error).sum()
            visibility_loss = (visible(scene, selected, views[name]) - cover).abs().mean() if coverage_weight else photo_loss.new_zeros(())
            (photo_loss + coverage_weight * visibility_loss).backward()
            optimizer.step()
            with torch.no_grad():
                delta.clamp_(-limits, limits)
                loss_sum += torch.stack((photo_loss.detach(), visibility_loss.detach()))
        losses.append((loss_sum / len(cache)).tolist())
    torch.cuda.synchronize()
    return delta.detach(), dict(seconds=perf_counter() - start, mean_loss_by_pass=losses)


@torch.no_grad()
def audit(reference, old_selection, scenes, new_selection, degree, views, names):
    start = perf_counter()
    total = {key: tensor([0., 0., 0., 0.]) for key in scenes}
    ref_mass = tensor(0.)
    target_pixels = tensor(0.)
    for name in names:
        camera = views[name]
        target = visible(reference, old_selection, camera)
        rgb = color(reference, degree, camera)
        mask = target > .02
        hidden = target < .001
        ref_mass += target.sum()
        target_pixels += mask.sum()
        for key, scene in scenes.items():
            cover = visible(scene, new_selection, camera)
            diff = (cover - target).abs()
            rgb_diff = (color(scene, degree, camera) - rgb).abs().mean(-1)
            total[key] += torch.stack((diff.sum(), diff[mask].sum(), cover[hidden].sum(),
                                       rgb_diff[mask].sum()))
    result = {}
    for key, sums in total.items():
        all_error, target_error, hidden_spill, rgb_error = sums.tolist()
        result[key] = dict(normalized_visible_error=all_error / float(ref_mass),
                           visible_mae=target_error / float(target_pixels),
                           hidden_spill_relative_to_target=hidden_spill / float(ref_mass),
                           visible_rgb_mae=rgb_error / float(target_pixels))
    return dict(frames=names, seconds=perf_counter() - start, variants=result)


def run(args):
    start = perf_counter()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    train, test = read_split(args.packets)
    a, b = json.loads(args.fold_manifest.read_text())["frames_by_fold"]
    if set(a) & set(b) or set(a) | set(b) != set(train):
        raise ValueError("Invalid frozen surface-fit split")
    fit_names, audit_names = a[::args.stride], b[::args.stride]
    views = camera_parameters(args.cameras, fit_names + audit_names)
    with np.load(args.pairs) as support:
        pairs = support["groups"]
    reference, degree = load_cloud(args.reference)
    base, base_degree = load_cloud(args.projected)
    prefix = len(reference["means"]) - pairs.size
    if base_degree != degree or len(base["means"]) != prefix + len(pairs) or np.unique(pairs).size != pairs.size:
        raise ValueError("Nonmatching donor/replacement maps")
    keep = np.ones(len(reference["means"]), dtype=bool)
    keep[pairs.ravel()] = False
    for key in reference:
        if not torch.allclose(reference[key][keep], base[key][:prefix], atol=2e-6, rtol=2e-6):
            raise ValueError(f"Nonedited values changed for {key}")
    old_selection = tensor(~keep)[:, None]
    new_selection = tensor(np.arange(len(base["means"])) >= prefix)[:, None]
    initial = (base["means"][prefix:], base["scales"][prefix:],
               tensor(matrix_from_scene(base)[prefix:]), base["opacities"][prefix:])
    prep_s = perf_counter() - start
    cache_start = perf_counter()
    cache = {}
    with torch.no_grad():
        for name in fit_names:
            rgb = color(reference, degree, views[name])
            cover = visible(reference, old_selection, views[name])
            support = torch.maximum(cover, visible(base, new_selection, views[name]))
            # A modest global weight catches a replacement extending past the frozen support.
            weight = .1 + .9 * (support / .05).clamp_max(1.)
            cache[name] = rgb, cover, weight / weight.sum()
    torch.cuda.synchronize()
    cache_s = perf_counter() - cache_start
    raw = PlyData.read(args.reference)["vertex"].data
    original = (reference["means"].cpu().numpy(), np.column_stack([raw[f"scale_{i}"] for i in range(3)]),
                np.column_stack([raw[f"rot_{i}"] for i in range(4)]), raw["opacity"],
                reference["colors"].cpu().numpy())
    manifest = dict(input=str(args.reference), moment=str(args.moment), projected=str(args.projected))
    scenes = {"projected": base, "moment": load_cloud(args.moment)[0]}
    report = {}
    for key, coverage_weight in (("rgb_teacher", 0.), ("visible_teacher", args.coverage_weight)):
        delta, report[key] = fit(base, initial, prefix, degree, new_selection, views, cache,
                                 args.steps, coverage_weight)
        map_path = args.output / f"{key}.ply"
        export_start = perf_counter()
        params = local_update(initial, delta, shape=True)
        as_ply(map_path, original, pairs, params, base["colors"][prefix:].cpu().numpy())
        exported, _ = load_cloud(map_path)
        predicted = updated_scene(base, initial, prefix, delta)
        for key_param in ("means", "quats", "scales", "opacities"):
            left, right = predicted[key_param], exported[key_param]
            error = (left * right).sum(-1).abs() - 1 if key_param == "quats" else left - right
            if float(error.abs().max()) > 1e-5:
                raise ValueError(f"Mismatch in {key_param} after export")
        normal_error = ((params[0] - initial[0]) * initial[2][:, :, 2]).sum(1).abs().max()
        report[key].update(export_seconds=perf_counter() - export_start,
                           max_normal_shift_m=float(normal_error),
                           max_normal_scale_delta_m=float((params[1][:, 2] - initial[1][:, 2]).abs().max()))
        manifest[key] = str(map_path)
        scenes[key] = exported
        print(key, report[key], flush=True)
    optimization_wall = perf_counter() - start
    diagnostics = audit(reference, old_selection, scenes, new_selection, degree, views, audit_names)
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "fit.json", dict(fitting_frames=fit_names, split=[len(train), len(test)],
               pairs=len(pairs), final_gaussians=len(base["means"]), prep_seconds=prep_s,
               teacher_cache_seconds=cache_s, both_arms_wall_seconds=optimization_wall,
               per_arm=report, independent_camera_projection=diagnostics, steps=args.steps,
               coverage_weight=args.coverage_weight))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "projected", "moment", "pairs", "fold_manifest", "packets", "cameras", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--steps", type=int, default=3, help="Passes over the selected fit frames")
    parser.add_argument("--coverage-weight", type=float, default=1.)
    run(parser.parse_args())
