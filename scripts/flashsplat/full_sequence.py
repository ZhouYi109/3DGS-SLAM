"""Fuse and render semantic instances on every E038 camera view."""
import argparse
from bisect import bisect_left
import colorsys
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from parking_demo import PIPE, GaussianModel, camera, flashsplat_render, stop
from parking_distill import image_for, rasterizer, read_extrinsics_binary, read_intrinsics_binary
from parking_fusion import coordinates, pixel_centers, surface, warp_mask, world_surface


UNKNOWN = 256  # E047 uses IDs 0 through 255, including 255.
CAR_IDS = (257, 258)


def read_mask(folder, name, device):
    with Image.open(folder / name) as img:
        mask = np.array(img, dtype=np.int32)
    if mask.ndim != 2 or mask.max() >= UNKNOWN:
        raise ValueError(f"Unexpected E047 mask format: {name}")
    return torch.as_tensor(mask, device=device)


@torch.no_grad()
def supervise(args, names, views, scene, black):
    start = perf_counter()
    mask_dir = args.root / "GaussianGrouping/data/mid360-lm-uncapped/object_mask"
    keys = sorted(set(names[::args.stride]) | {names[-1]})
    key_masks = {name: read_mask(mask_dir, name, black.device) for name in keys}
    key_depth = {name: surface(scene, views[name], black) for name in keys}
    pixels = pixel_centers(views[names[0]], black.device)
    xyz = scene.get_xyz.detach()
    evidence = torch.zeros((UNKNOWN, len(xyz)), device=black.device)
    supervise_masks = {}
    coverage = []
    promoted = 0
    for name in names:
        view = views[name]
        if name in key_masks:
            mask = key_masks[name]
            depth, alpha = key_depth[name]
            source_weight = 1.0
        else:
            depth, alpha = surface(scene, view, black)
            points = world_surface(view, depth, pixels)
            offset = bisect_left(keys, name)
            left, right = keys[offset - 1], keys[offset]
            a = warp_mask(views[left], points, key_masks[left], *key_depth[left], alpha, UNKNOWN)
            b = warp_mask(views[right], points, key_masks[right], *key_depth[right], alpha, UNKNOWN)
            mask = torch.where(a == UNKNOWN, b, torch.where((b == UNKNOWN) | (a == b), a, UNKNOWN))
            covered = float((mask != UNKNOWN).float().mean())
            if covered < args.coverage:
                mask = read_mask(mask_dir, name, black.device)
                source_weight = 0.8
                promoted += 1
            else:
                coverage.append(covered)
                source_weight = 0.35
        counts = flashsplat_render(view, scene, PIPE, black, gt_mask=mask,
                                   obj_num=UNKNOWN)["used_count"][:UNKNOWN]
        x, y, z, valid = coordinates(view, xyz)
        near = valid & (alpha[y, x] > 0.65) & ((depth[y, x] - z).abs() < 0.22 + 0.04 * z.clamp_min(0))
        evidence += counts * torch.where(near, source_weight, 0.28 * source_weight)
        # Keep a compact CPU mask cache for the opacity fit.
        if source_weight > 0.35:
            supervise_masks[name] = mask.cpu().numpy().astype(np.uint8)
    support, labels = evidence.max(0)
    total = evidence.sum(0)
    ratio = (support / total.clamp_min(1e-5)).clamp(0, 1)
    labels = torch.where((support >= 0.03) & (ratio >= 0.32), labels, 0)
    return labels, ratio, supervise_masks, dict(
        fixed_keyframes=len(keys), fallback_keyframes=promoted, propagated_views=len(coverage),
        propagated_coverage=float(np.mean(coverage)) if coverage else None,
        supervision_seconds=stop(start),
    )


def fit_opacity(scene, views, masks, labels, initial, steps, black):
    start = perf_counter()
    active = labels > 0
    current_labels = labels[active]
    opacity = scene.get_opacity.detach().reshape(-1)
    bound = opacity[active].clamp_min(1e-5).reciprocal().clamp_max(1.35)
    initial = initial[active].clamp(0.01, 0.99)
    logits = torch.nn.Parameter(torch.logit(initial / bound))
    opt = torch.optim.Adam([logits], lr=0.10, fused=True)
    geometry = dict(means3D=scene.get_xyz.detach(), means2D=torch.zeros_like(scene.get_xyz),
                    opacities=scene.get_opacity.detach(), scales=scene.get_scaling.detach(),
                    rotations=scene.get_rotation.detach())
    present = set(current_labels.unique().tolist())
    usable = []
    for name, mask in masks.items():
        counts = np.bincount(mask.ravel(), minlength=UNKNOWN)
        ids = np.array(sorted(i for i in present if counts[i] >= 20))
        if len(ids):
            usable.append((name, ids, np.sqrt(counts[ids])))
    if not usable:
        raise RuntimeError("No usable instance masks")
    rasters = {name: rasterizer(views[name], black) for name, _, _ in usable}
    rng = np.random.default_rng(53)
    defaults = torch.zeros_like(opacity)
    for step in range(steps):
        if step % len(usable) == 0:
            order = rng.permutation(len(usable))
        name, ids, weights = usable[order[step % len(usable)]]
        chosen = rng.choice(ids, size=min(3, len(ids)), replace=False, p=weights / weights.sum())
        selected = torch.as_tensor(np.pad(chosen, (0, 3 - len(chosen))), device=labels.device)
        target = torch.as_tensor(masks[name], device=labels.device)[None] == selected[:, None, None]
        opt.zero_grad(set_to_none=True)
        ratios = bound * logits.sigmoid()
        all_ratios = defaults.masked_scatter(active, ratios)
        colors = (labels[:, None] == selected) * all_ratios[:, None]
        rendered = rasters[name](colors_precomp=colors.contiguous(), **geometry)[0]
        loss = F.binary_cross_entropy(rendered.clamp(1e-5, 1 - 1e-5), target.float(), reduction="none")
        weight = torch.where(target, 5.0, 1.0) * (selected[:, None, None] > 0)
        ((loss * weight).mean() + 0.006 * (ratios - initial).square().mean()).backward()
        opt.step()
    with torch.no_grad():
        result = defaults.masked_scatter(active, bound * logits.sigmoid())
    return result, stop(start)


@torch.no_grad()
def add_parking_instances(scene, labels, ratios, directory):
    opacity = torch.as_tensor(np.load(directory / "instance_opacity.npy"), device=labels.device)
    parking = torch.as_tensor(np.load(directory / "labels.npy"), device=labels.device).long()
    if opacity.shape != (len(labels), 2) or parking.shape != labels.shape:
        raise ValueError("E052 parking output does not match E038")
    selected = parking > 0
    object_opacity = opacity.gather(1, (parking - 1).clamp_min(0)[:, None]).flatten()
    labels = torch.where(selected, parking + UNKNOWN, labels)
    ratios = torch.where(selected, object_opacity / scene.get_opacity.flatten().clamp_min(1e-5), ratios)
    return labels, ratios


@torch.no_grad()
def classify(view, scene, labels, ratios, black, cutoff):
    # A first pass identifies exactly which global IDs contribute to this view.
    visible = flashsplat_render(view, scene, PIPE, black)["used_count"].sum(0) > 0
    ids = labels[visible & (labels > 0)].unique()
    mass = black.new_zeros((view.image_height, view.image_width))
    winners = torch.zeros_like(mass, dtype=torch.long)
    for batch in ids.split(3):
        if not len(batch):
            continue
        padded = F.pad(batch, (0, 3 - len(batch)), value=-1)
        colors = (labels[:, None] == padded) * ratios[:, None]
        scores = flashsplat_render(view, scene, PIPE, black, override_color=colors.contiguous())["render"]
        best, channel = scores.max(0)
        replace = best > mass
        winners = torch.where(replace, padded[channel], winners)
        mass = torch.maximum(mass, best)
    return torch.where(mass >= cutoff, winners, 0).cpu().numpy().astype(np.uint16)


def colors_by_id():
    table = np.zeros((259, 3), dtype=np.uint8)
    for i in range(1, len(table)):
        hue = (i * 0.61803398875) % 1
        table[i] = np.array(colorsys.hsv_to_rgb(hue, 0.73, 1.0)) * 255
    table[list(CAR_IDS)] = [[42, 220, 190], [255, 157, 46]]
    return table


def render_sequence(args, split, names, test, views, scene, labels, ratios, black):
    start = perf_counter()
    frames = args.output / "frames"
    ids_dir = args.output / "ids"
    frames.mkdir()
    ids_dir.mkdir()
    palette = colors_by_id()
    records = []
    for index, name in enumerate(names):
        ids = classify(views[name], scene, labels, ratios, black, args.cut)
        rgb = image_for(split, name)
        overlay = rgb.copy()
        foreground = ids > 0
        overlay[foreground] = (0.50 * rgb[foreground] + 0.50 * palette[ids[foreground]]).astype(np.uint8)
        h, w = ids.shape
        canvas = Image.new("RGB", (2 * w, h + 30), "#152224")
        canvas.paste(Image.fromarray(rgb), (0, 30))
        canvas.paste(Image.fromarray(overlay), (w, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), f"{name}   {'HELD-OUT' if name in test else 'TRAIN VIEW'}", fill="white")
        draw.text((w + 12, 8), "E053   FASTGS INSTANCE LABELS", fill="white")
        canvas.save(frames / f"{index:06}.jpg", quality=83)
        Image.fromarray(ids).save(ids_dir / name)
        records.append(dict(name=name, heldout=name in test, coverage=float(foreground.mean()),
                            objects=int(np.unique(ids[foreground]).size)))
        if (index + 1) % 200 == 0:
            print(f"Rendered {index + 1}/{len(names)}", flush=True)
    return records, stop(start)


def run(args):
    start = perf_counter()
    split = args.root / "datasets/mid360/E038"
    training = sorted((split / "train.txt").read_text().splitlines())
    test = set((split / "test.txt").read_text().splitlines())
    names = sorted(set(training) | test)
    if len(training) != 1157 or len(test) != 166 or len(names) != 1323:
        raise ValueError("Unexpected E038 split")
    model = split / "sparse/0"
    intr = read_intrinsics_binary(str(model / "cameras.bin"))
    pose = {row.name: row for row in read_extrinsics_binary(str(model / "images.bin")).values()}
    views = {name: camera(pose[name], intr[pose[name].camera_id]) for name in names}
    scene = GaussianModel(3)
    scene.load_ply(str(args.root / "FastGS/runs/E038/point_cloud/iteration_30000/point_cloud.ply"))
    black = torch.zeros(3, device="cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    labels, init, cached, report = supervise(args, training, views, scene, black)
    ratios, fit_seconds = fit_opacity(scene, views, cached, labels, init, args.steps, black)
    labels, ratios = add_parking_instances(scene, labels, ratios, args.parking)
    np.save(args.output / "labels.npy", labels.cpu().numpy().astype(np.uint16))
    np.save(args.output / "instance_opacity.npy", (scene.get_opacity.flatten() * ratios).detach().cpu().numpy())
    print(f"Fused {len(training)} training frames in {stop(start):.2f}s", flush=True)
    records, render_seconds = render_sequence(args, split, names, test, views, scene, labels, ratios, black)
    report.update(gpu=torch.cuda.get_device_name(), train_frames=len(training), heldout_frames=len(test),
                  rendered_frames=len(records), gaussians=len(labels),
                  labeled_gaussians=int((labels > 0).sum()), foreground_ids=int((labels.unique() > 0).sum()),
                  steps=args.steps, opacity_fit_seconds=fit_seconds, render_seconds=render_seconds,
                  wall_seconds=stop(start), views=records)
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.home() / "remotecode-bit")
    parser.add_argument("--parking", type=Path, default=Path.home() / "remotecode-bit/FlashSplat/runs/E052")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--coverage", type=float, default=0.65)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--cut", type=float, default=0.44)
    run(parser.parse_args())
