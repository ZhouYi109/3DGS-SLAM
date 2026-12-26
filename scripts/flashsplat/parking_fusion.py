"""Fuse sparse 2D instance masks on the frozen E038 FastGS map."""
import argparse
import json
from math import tan
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
import torch.nn.functional as F

from parking_demo import (
    PIPE, GaussianModel, camera, clean_mask, flashsplat_render, predictor, project,
    prompt_mask, read_extrinsics_binary, read_intrinsics_binary, refine_image, stop, vote,
)
from parking_distill import export, image_for, rasterizer
from parking_report import measure


def surface(scene, view, black):
    rendered = flashsplat_render(view, scene, PIPE, black)
    alpha = rendered["alpha"].squeeze()
    depth = rendered["depth"].squeeze() / alpha.clamp_min(1e-5)
    return depth, alpha


def calibration(view):
    width, height = view.image_width, view.image_height
    focal = (width / (2 * tan(view.FoVx / 2)), height / (2 * tan(view.FoVy / 2)))
    return focal, ((width - 1) / 2, (height - 1) / 2)


def pixel_centers(view, device):
    y, x = torch.meshgrid(torch.arange(view.image_height, device=device),
                          torch.arange(view.image_width, device=device), indexing="ij")
    return torch.stack((x, y), dim=-1)


def world_surface(view, depth, pixels):
    focal, center = calibration(view)
    focal = depth.new_tensor(focal)
    center = depth.new_tensor(center)
    camera_points = torch.cat(((pixels - center) / focal * depth[..., None],
                               depth[..., None]), dim=-1)
    inverse = torch.linalg.inv(view.world_view_transform)
    return camera_points @ inverse[:3, :3] + inverse[3, :3]


def coordinates(view, points):
    local = points @ view.world_view_transform[:3, :3] + view.world_view_transform[3, :3]
    focal, center = calibration(view)
    z = local[..., 2]
    pixels = local[..., :2] / z.clamp_min(0.01)[..., None] * z.new_tensor(focal) + z.new_tensor(center)
    x, y = pixels.round().long().unbind(-1)
    valid = (z > 0) & (x >= 0) & (x < view.image_width) & (y >= 0) & (y < view.image_height)
    return x.clamp(0, view.image_width - 1), y.clamp(0, view.image_height - 1), z, valid


def warp_mask(view, points, mask, depth, alpha, target_alpha, unknown=3):
    x, y, z, valid = coordinates(view, points)
    tolerance = 0.18 + 0.035 * z.clamp_min(0)
    valid &= (target_alpha > 0.65) & (alpha[y, x] > 0.65) & ((depth[y, x] - z).abs() < tolerance)
    return torch.where(valid, mask[y, x], unknown)


def propagate(name, keys, views, depths, masks, pixels):
    depth, alpha = depths[name]
    world = world_surface(views[name], depth, pixels)
    # Use the nearest observed mask on each side to avoid propagating a single mistake.
    before = [key for key in keys if key < name]
    after = [key for key in keys if key > name]
    sources = before[-1:] + after[:1]
    first = sources[0]
    result = warp_mask(views[first], world, masks[first], *depths[first], alpha)
    if len(sources) == 2:
        second = sources[1]
        other = warp_mask(views[second], world, masks[second], *depths[second], alpha)
        result = torch.where(result == 3, other, torch.where((other == 3) | (result == other), result, 3))
    return result


def mask_weight(mask, keyframe):
    labels = mask.cpu().numpy()
    boundary = np.zeros(labels.shape, dtype=bool)
    for instance in (1, 2):
        region = labels == instance
        boundary |= ndimage.binary_dilation(region, iterations=3) ^ ndimage.binary_erosion(region, iterations=3)
    # Reprojection has the weakest support near a depth or instance discontinuity.
    weight = np.where(boundary, 5.0 if keyframe else 0.5, np.where(labels > 0, 2.0, 1.0))
    weight *= 1.0 if keyframe else 0.60
    weight[labels == 3] = 0
    return torch.as_tensor(weight, device=mask.device, dtype=torch.float32)


@torch.no_grad()
def collect(args, data, names, scene, views, prior, sam, basis, black):
    setup, split = data
    start = perf_counter()
    key_names = sorted(set(names[::args.stride]) | set(setup["fit"]) | {names[-1]})
    pixels = pixel_centers(views[names[0]], black.device)
    depths = {name: surface(scene, views[name], black) for name in names}
    depth_seconds = stop(start)
    start = perf_counter()
    targets = {}
    seeds = {}

    def segment(name):
        image = image_for(split, name)
        if name in setup["fit"]:
            mask = prompt_mask(sam, image, name, setup["fit"][name])
        else:
            seed = seeds.pop(name, None)
            if seed is None:
                seed = clean_mask(project(views[name], scene, prior, basis, args.cut))
            mask = refine_image(sam, image, seed)
        targets[name] = torch.as_tensor(mask, device=black.device)

    for name in key_names:
        segment(name)
    sam_seconds = stop(start)
    start = perf_counter()
    promoted = []
    if args.promote:
        reliability = []
        for name in names:
            if name not in targets:
                moved = propagate(name, key_names, views, depths, targets, pixels)
                seed = clean_mask(project(views[name], scene, prior, basis, args.cut))
                seeds[name] = seed
                expected = torch.as_tensor(seed, device=black.device)
                region = expected > 0
                support = ((moved == expected) & region).sum() / region.sum().clamp_min(1)
                reliability.append((float(support), name))
        promoted = [name for _, name in sorted(reliability)[:args.promote]]
    screening_seconds = stop(start)
    start = perf_counter()
    for name in promoted:
        segment(name)
    sam_seconds += stop(start)
    key_names = sorted(targets)
    start = perf_counter()
    foreground = torch.zeros((3, len(prior)), device=black.device)
    masks, weights = [], []
    propagated = []
    points = scene.get_xyz.detach()
    for name in names:
        keyframe = name in targets
        mask = targets[name] if keyframe else propagate(name, key_names, views, depths, targets, pixels)
        if not keyframe:
            propagated.append((mask < 3).float().mean())
        evidence = vote(views[name], scene, black, mask)[:3]
        if not args.no_depth_gate:
            depth, alpha = depths[name]
            x, y, z, valid = coordinates(views[name], points)
            delta = (depth[y, x] - z).abs()
            close = valid & (alpha[y, x] > 0.65) & (delta < 0.22 + 0.04 * z.clamp_min(0))
            evidence *= torch.where(close, 1.0, 0.28)
        foreground += evidence * (1.0 if keyframe else 0.35)
        masks.append(mask.clamp_max(2).long())
        weights.append(mask_weight(mask, keyframe))
    coverage = float(torch.stack(propagated).mean()) if propagated else None
    return foreground, masks, weights, dict(
        keyframes=key_names, promoted=promoted, propagated_frames=len(propagated),
        propagation_coverage=coverage, depth_seconds=depth_seconds, sam_seconds=sam_seconds,
        screening_seconds=screening_seconds, propagation_and_vote_seconds=stop(start),
    )


def fit(scene, views, masks, weights, evidence, prior, steps, basis):
    start = perf_counter()
    amount = evidence.sum(dim=0)
    foreground = evidence[1:].T
    active = (prior > 0) | (foreground.max(1).values > 0.045 + 0.07 * amount)
    index = torch.nonzero(active).flatten()
    if not len(index):
        raise RuntimeError("No supported foreground Gaussians")
    # Diagonal visibility-weighted least squares for the per-Gaussian one-hot observations.
    prior_weight = 0.18 + 0.04 * amount[active]
    estimate = (foreground[active] + prior_weight[:, None] * basis[prior[active], 1:]) / (
        amount[active] + prior_weight)[:, None]
    estimate = estimate.clamp(0.01, 0.99)
    initial = torch.zeros((len(prior), 2), device=prior.device).index_copy(0, index, estimate)
    geometry = dict(means3D=scene.get_xyz.detach(), means2D=torch.zeros_like(scene.get_xyz),
                    opacities=scene.get_opacity.detach(), scales=scene.get_scaling.detach(),
                    rotations=scene.get_rotation.detach())
    # Multiplying RGB alpha contributions by a learned ratio implements an independent
    # instance opacity while retaining FastGS visibility. The extra headroom can recover thin details.
    limit = geometry["opacities"][active].clamp_min(1e-5).reciprocal().clamp_max(1.35)
    values = torch.nn.Parameter(torch.logit(estimate / limit))
    optimizer = torch.optim.Adam([values], lr=0.1, fused=True)
    rasters = [rasterizer(view, basis[0]) for view in views]
    rng = np.random.default_rng(52)
    history = []
    for step in range(steps):
        if step % len(views) == 0:
            order = rng.permutation(len(views))
        index_view = order[step % len(views)]
        optimizer.zero_grad(set_to_none=True)
        ratio = limit * values.sigmoid()
        complete = initial.index_copy(0, index, ratio)
        colors = torch.cat((torch.zeros_like(complete[:, :1]), complete), dim=1)
        rendered = rasters[index_view](colors_precomp=colors, **geometry)[0][1:]
        target = masks[index_view] == torch.arange(1, 3, device=prior.device)[:, None, None]
        loss = (F.binary_cross_entropy(rendered.clamp(1e-5, 1 - 1e-5), target.float(), reduction="none")
                * weights[index_view]).mean()
        rival = (ratio[:, 0] * ratio[:, 1]).mean()
        loss = loss + 0.012 * rival + 0.005 * (ratio - estimate).square().mean()
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0 or step + 1 == steps:
            history.append(float(loss.detach()))
    with torch.no_grad():
        ratios = initial.index_copy(0, index, limit * values.sigmoid())
        colors = torch.cat(((1 - ratios.max(1, keepdim=True).values).clamp_min(0), ratios), dim=1)
    return colors, len(index), history, stop(start)


@torch.no_grad()
def calibrate(path, setup, scene, views, colors, basis):
    annotations = json.loads(path.read_text())
    if not annotations or set(annotations) - set(setup["dev"]):
        raise ValueError("Threshold calibration must use development frames only")
    cuts = [0.40, 0.44, 0.48, 0.52, 0.56, 0.60]
    scores = np.zeros((2, len(cuts)))
    for name, polygons in annotations.items():
        view = views[name]
        rendered = flashsplat_render(view, scene, PIPE, basis[0], override_color=colors)["render"]
        mass, instance = rendered[1:].max(0)
        mass, instance = mass.cpu().numpy(), instance.cpu().numpy()
        for index, polygon in enumerate(polygons):
            ref = Image.new("1", (view.image_width, view.image_height))
            ImageDraw.Draw(ref).polygon([tuple(point) for point in polygon], fill=1)
            reference = np.asarray(ref, dtype=bool)
            for col, threshold in enumerate(cuts):
                predicted = clean_mask(((mass >= threshold) & (instance == index)).astype(np.uint8)) > 0
                result = measure(predicted, reference)
                scores[index, col] += 0.65 * result["boundary_f1"] + 0.35 * result["iou"]
    return [cuts[i] for i in scores.argmax(1)]


def run(args):
    begin = perf_counter()
    split = args.root / "datasets/mid360/E038"
    setup = json.loads(args.prompts.read_text())
    train_names = (split / "train.txt").read_text().splitlines()
    tests = set((split / "test.txt").read_text().splitlines())
    names = sorted(name for name in train_names if 388 <= int(Path(name).stem) <= 480
                   and name not in setup["dev"])
    if (set(names) & tests or set(setup["fit"]) - set(names) or set(setup["test"]) - tests):
        raise ValueError("Invalid E038 training and evaluation split")
    model = split / "sparse/0"
    intr = read_intrinsics_binary(str(model / "cameras.bin"))
    records = {row.name: row for row in read_extrinsics_binary(str(model / "images.bin")).values()}
    views = {name: camera(records[name], intr[records[name].camera_id])
             for name in names + setup["dev"] + setup["test"]}
    scene = GaussianModel(3)
    scene.load_ply(str(args.root / "FastGS/runs/E038/point_cloud/iteration_30000/point_cloud.ply"))
    prior = torch.as_tensor(np.load(args.seed / "labels.npy"), dtype=torch.long, device="cuda")
    if len(prior) != 205635 or prior.shape != (len(scene.get_xyz),):
        raise ValueError("The seed label order must match the E038 PLY")
    args.output.mkdir(parents=True, exist_ok=False)
    basis = torch.eye(3, device="cuda")
    black = torch.zeros(3, device="cuda")
    sam = predictor(args)
    evidence, masks, weights, timings = collect(args, (setup, split), names, scene, views, prior, sam, basis, black)
    colors, active, losses, fit_seconds = fit(
        scene, [views[name] for name in names], masks, weights, evidence, prior, args.steps, basis)
    instance_opacity = scene.get_opacity.detach() * colors[:, 1:]
    labels = colors.argmax(1)
    np.save(args.output / "instance_opacity.npy", instance_opacity.cpu().numpy())
    np.save(args.output / "labels.npy", labels.cpu().numpy().astype(np.uint8))
    calibration_start = perf_counter()
    if args.dev_reference:
        args.cut = calibrate(args.dev_reference, setup, scene, views, colors, basis)
    calibration_seconds = stop(calibration_start)
    refine_seconds = export(args, split, setup, scene, views, colors, sam, black, args.previous)
    report = dict(timings, gpu=torch.cuda.get_device_name(), fit=names, box_views=list(setup["fit"]),
                  dev=setup["dev"], test=setup["test"], gaussians=len(prior), candidates=active,
                  labeled=torch.bincount(labels, minlength=3).tolist(), depth_gate=not args.no_depth_gate,
                  steps=args.steps, losses=losses, fit_seconds=fit_seconds, image_refine=True,
                  image_refine_seconds=refine_seconds, previous_id="E051", experiment_id="E052",
                  mask_cut=args.cut, calibration_seconds=calibration_seconds,
                  wall_inside_python=stop(begin))
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("seed", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.home() / "remotecode-bit")
    parser.add_argument("--vit-l", type=Path)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--promote", type=int, default=10)
    parser.add_argument("--cut", type=float, default=0.48)
    parser.add_argument("--dev-reference", type=Path)
    parser.add_argument("--no-depth-gate", action="store_true")
    parser.set_defaults(crop_refine=True)
    config = parser.parse_args()
    if config.stride < 1 or min(config.steps, config.promote) < 0:
        parser.error("stride must be positive and other fit controls must be non-negative")
    run(config)
