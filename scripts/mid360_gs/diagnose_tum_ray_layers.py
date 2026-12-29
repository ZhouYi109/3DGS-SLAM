"""Replay gsplat's per-ray alpha compositing on high-error held-out TUM pixels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from score_tum_rgbd import load_cloud, rasterization, tensor
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


SURFACES = {"primary": (.10, .30), "narrow": (.075, .35), "wide": (.15, .25)}
LABELS = ("unresolved", "mixing", "surface_offset", "both")


def ray_intersections(meta, pixels, width):
    tile_size = meta["tile_size"]
    x, y = pixels % width, pixels // width
    tile = y // tile_size * meta["tile_width"] + x // tile_size
    flatten = meta["flatten_ids"].long()
    offsets = meta["isect_offsets"].flatten().long()
    offsets = torch.cat((offsets, offsets.new_tensor([len(flatten)])))
    start, end = offsets[tile], offsets[tile + 1]
    slots = start[:, None] + torch.arange(int((end - start).max()), device=pixels.device)
    inside = slots < end[:, None]
    ids = flatten[slots.clamp_max(len(flatten) - 1)]
    px, py = torch.stack((x, y), dim=-1).float().add(.5).unbind(-1)
    mean_x, mean_y = meta["means2d"][ids].unbind(-1)
    dx, dy = mean_x - px[:, None], mean_y - py[:, None]
    xx, xy, yy = meta["conics"][ids].unbind(-1)
    sigma = .5 * (xx * dx.square() + yy * dy.square()) + xy * dx * dy
    alpha = (meta["opacities"][ids] * torch.exp(-sigma)).clamp_max(.999)
    alpha = torch.where(inside & (sigma >= 0) & (alpha >= 1 / 255), alpha, 0.)
    depths = meta["depths"][ids]
    return depths, alpha, inside


def composite(depths, alpha):
    remaining = (1. - alpha).cumprod(dim=1)
    prior = torch.cat((torch.ones_like(remaining[:, :1]), remaining[:, :-1]), dim=1)
    # gsplat excludes the contribution that first takes transmittance to 1e-4 or below.
    weights = torch.where(remaining > 1e-4, alpha * prior, 0.)
    accumulation = weights.sum(dim=1)
    expected = (weights * depths).sum(dim=1) / accumulation.clamp_min(1e-10)
    return weights, accumulation, expected


def replay(meta, pixels, width):
    depths, alpha, inside = ray_intersections(meta, pixels, width)
    weights, accumulation, expected = composite(depths, alpha)
    ordered = torch.where(inside, depths, torch.inf).contiguous()
    return ordered, weights, accumulation, expected


def gather(values, index):
    return values.gather(1, index[:, None])[:, 0]


def first_surface(depths, weights, cumulative, gt, expected, gt_mass, width_m, minimum_mass):
    ends = torch.searchsorted(depths, depths + width_m, right=True)
    prefix = torch.cat((torch.zeros_like(cumulative[:, :1]), cumulative), dim=1)
    mass = prefix.gather(1, ends) - prefix[:, :-1]
    major = (mass >= minimum_mass) & (weights > 0)
    found = major.any(dim=1)
    start = major.int().argmax(dim=1)
    first_mass = gather(mass, start)
    midpoint = gather(prefix, start) + first_mass * .5
    median_idx = torch.searchsorted(cumulative, midpoint[:, None]).flatten().clamp_max(depths.shape[1] - 1)
    first = torch.where(found, gather(depths, median_idx), torch.nan)
    error = (first - gt).abs()
    blend_shift = (expected - first).abs()
    far_mass = (weights * (depths >= first[:, None] + .25)).sum(dim=1)
    near_mass = (weights * (depths <= first[:, None] - .25)).sum(dim=1)
    outside_mass = near_mass + far_mass
    mixing = found & (error <= .10) & (outside_mass >= .20)
    offset = found & (error >= .25) & (gt_mass < .10)
    mixed_offset = offset & (blend_shift >= .20) & (outside_mass >= .20)
    category = torch.zeros_like(start, dtype=torch.uint8)
    category[mixing] = 1
    category[offset] = 2
    category[mixed_offset] = 3
    second_modes = (mass >= .20) & (weights > 0) & (depths >= first[:, None] + .25)
    return dict(first_m=first, first_weight=torch.where(found, first_mass, 0.), category=category,
                far_weight=far_mass, near_weight=near_mass, compact_background=second_modes.any(dim=1))


def analyze_rays(meta, pixels, width, gt, expected, alpha):
    depths, raw_weights, reconstructed_alpha, reconstructed_depth = replay(meta, pixels, width)
    weights = raw_weights / reconstructed_alpha[:, None].clamp_min(1e-10)
    cumulative = weights.cumsum(dim=1).contiguous()
    under = (depths < gt[:, None] - .10)
    over = (depths > gt[:, None] + .10)
    gt_weight = (weights * ~(under | over)).sum(dim=1)
    front_of_gt = (weights * under).sum(dim=1)
    back_of_gt = (weights * over).sum(dim=1)
    qs = weights.new_tensor([.1, .5, .9]).expand(len(weights), -1).contiguous()
    quantiles = depths.gather(1, torch.searchsorted(cumulative, qs).clamp_max(depths.shape[1] - 1))
    records = dict(x=pixels % width, y=pixels // width, gt_m=gt, expected_m=expected, alpha=alpha,
                   reconstructed_m=reconstructed_depth, reconstructed_alpha=reconstructed_alpha,
                   gt_weight=gt_weight, front_of_gt_weight=front_of_gt, back_of_gt_weight=back_of_gt,
                   z10_m=quantiles[:, 0], z50_m=quantiles[:, 1], z90_m=quantiles[:, 2],
                   contributors=(raw_weights > 0).sum(dim=1))
    for name, (window, minimum) in SURFACES.items():
        for key, value in first_surface(depths, weights, cumulative, gt, expected, gt_weight, window, minimum).items():
            records[f"{name}_{key}"] = value
    return records, depths, raw_weights


def summarize(data, variant="primary"):
    err = np.abs(data["expected_m"] - data["gt_m"])
    first_error = np.abs(data[f"{variant}_first_m"] - data["gt_m"])
    finite = np.isfinite(first_error)
    squared = np.square(err, dtype=np.float64)
    counts = {}
    for index, label in enumerate(LABELS):
        selected = data[f"{variant}_category"] == index
        counts[label] = dict(pixels=int(selected.sum()), share=float(selected.mean()),
                             squared_error_share=float(squared[selected].sum() / squared.sum()),
                             gt_confirmed=int((selected & (data["gt_neighbor_hits"] >= 2)).sum()))
        if variant == "primary":
            counts[label]["first_confirmed"] = int((selected & (data["first_neighbor_hits"] >= 2)).sum())
    rmse = lambda values: float(np.sqrt(np.square(values, dtype=np.float64).mean()))
    return dict(pixels=len(err), first_found=int(finite.sum()), categories=counts,
                gt_weight_median=float(np.median(data["gt_weight"])),
                weight_before_gt_median=float(np.median(data["front_of_gt_weight"])),
                weight_after_gt_median=float(np.median(data["back_of_gt_weight"])),
                typical_span_m=float(np.median(data["z90_m"] - data["z10_m"])),
                expected_rmse_on_same_rays_m=rmse(err[finite]), first_rmse_m=rmse(first_error[finite]),
                first_near_gt_pixels=int((first_error <= .1).sum()),
                first_still_large_pixels=int((first_error > .5).sum()),
                compact_background_in_mixing=int(((data[f"{variant}_category"] == 1)
                                                   & data[f"{variant}_compact_background"]).sum()))


def neighbor_support(data, camera, frames, cameras, intr, depth_scale, x, y, depths):
    """Check axial-depth agreement at a 3x3 Kinect neighborhood in adjacent holdouts."""
    fx, fy, cx, cy = intr.params
    finite = np.isfinite(depths)
    depths = np.where(finite, depths, 0.)
    camera_points = np.stack(((x + .5 - cx) * depths / fx, (y + .5 - cy) * depths / fy, depths), axis=-1)
    world = (camera_points - camera.tvec) @ qvec2rotmat(camera.qvec)
    hits = np.zeros(len(x), dtype=np.uint8)
    for frame in frames:
        target = cameras[frame]
        points = world @ qvec2rotmat(target.qvec).T + target.tvec
        z = points[:, 2]
        front = finite & (z > .1)
        safe_z = np.where(front, z, 1.)
        u = np.floor(fx * points[:, 0] / safe_z + cx).astype(np.int64)
        v = np.floor(fy * points[:, 1] / safe_z + cy).astype(np.int64)
        inside = front & (u >= 1) & (u < intr.width - 1) & (v >= 1) & (v < intr.height - 1)
        ids = np.flatnonzero(inside)
        with Image.open(data / "test_depth" / frame) as image:
            observed = np.asarray(image, dtype=np.float32) / depth_scale
        rows, cols = np.mgrid[-1:2, -1:2].reshape(2, -1)
        samples = observed[v[ids, None] + rows, u[ids, None] + cols]
        hits[ids] += np.any((samples > 0) & (np.abs(samples - z[ids, None]) <= .05), axis=1)
    return hits


@torch.no_grad()
def analyze(data, checkpoint, output, frames):
    frozen = (data / "test.txt").read_text().splitlines()
    if len(set(frames)) != len(frames) or not set(frames) <= set(frozen):
        raise ValueError("Frames must be unique members of the fixed TUM holdout")
    protocol = json.loads((data / "protocol.json").read_text())
    near, far = protocol["depth_range"]
    cameras = {v.name: v for v in read_extrinsics_binary(str(data / "sparse/0/images.bin")).values()}
    intr, = read_intrinsics_binary(str(data / "sparse/0/cameras.bin")).values()
    fx, fy, cx, cy = intr.params
    k = tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    scene, degree = load_cloud(checkpoint)
    output.mkdir(parents=True)
    all_frames = []
    summaries = {}
    examples = {}
    for frame in frames:
        pose = cameras[frame]
        view = torch.eye(4, device="cuda")
        view[:3, :3] = tensor(qvec2rotmat(pose.qvec))
        view[:3, 3] = tensor(pose.tvec)
        with Image.open(data / "test_depth" / frame) as image:
            gt = tensor(np.asarray(image, dtype=np.float32)).flatten() / protocol["depth_scale"]
        rendered, alpha, meta = rasterization(**scene, viewmats=view[None], Ks=k, width=intr.width,
                                               height=intr.height, sh_degree=degree, packed=True,
                                               render_mode="RGB+ED", eps2d=.3)
        expected = rendered[0, ..., -1].flatten()
        alpha = alpha.flatten()
        covered = (gt >= near) & (gt <= far) & (alpha >= .5) & torch.isfinite(expected) & (expected > 0)
        pixels = (covered & ((expected - gt).abs() > .50)).nonzero().flatten()
        pieces = []
        for indices in pixels.split(256):
            records, _, _ = analyze_rays(meta, indices, intr.width, gt[indices], expected[indices], alpha[indices])
            pieces.append({key: value.cpu().numpy() for key, value in records.items()})
        combined = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
        index = frozen.index(frame)
        neighbors = [name for name in frozen[max(0, index - 2):index + 3] if name != frame]
        for name, field in (("gt", "gt_m"), ("first", "primary_first_m")):
            combined[f"{name}_neighbor_hits"] = neighbor_support(
                data, pose, neighbors, cameras, intr, protocol["depth_scale"], combined["x"], combined["y"], combined[field],
            )
        depth_difference = np.abs(combined["expected_m"] - combined["reconstructed_m"])
        alpha_difference = np.abs(combined["alpha"] - combined["reconstructed_alpha"])
        if depth_difference.max() > .002 or alpha_difference.max() > .0005:
            raise RuntimeError(f"{frame}: ray weights do not reproduce the evaluator")
        result = summarize(combined)
        result.update(covered_pixels=int(covered.sum()), neighbors=neighbors, replay_depth_max_m=float(depth_difference.max()),
                      replay_alpha_max=float(alpha_difference.max()))
        summaries[frame] = result
        all_frames.append(combined)
        np.savez_compressed(output / f"{Path(frame).stem}-rays.npz", **combined)
        examples[frame] = {}
        for code, label in enumerate(LABELS):
            rows = np.flatnonzero(combined["primary_category"] == code)
            if not len(rows):
                continue
            rank = np.argsort(np.abs(combined["expected_m"][rows] - combined["gt_m"][rows]))
            row = rows[rank[len(rows) // 2]]
            _, depths, weights = analyze_rays(meta, pixels[row:row + 1], intr.width, gt[pixels[row:row + 1]],
                                               expected[pixels[row:row + 1]], alpha[pixels[row:row + 1]])
            hit = weights[0] > 0
            example = {key: value[row].item() for key, value in combined.items() if not key.startswith(("wide_", "narrow_"))}
            example = {key: value if np.isfinite(value) else None for key, value in example.items()}
            example.update(contributor_depth_m=depths[0, hit].tolist(), contributor_weight=weights[0, hit].tolist())
            examples[frame][label] = example
    combined = {key: np.concatenate([part[key] for part in all_frames]) for key in all_frames[0]}
    confirmed = combined["gt_neighbor_hits"] >= 2
    corroborated = {key: value[confirmed] for key, value in combined.items()}
    report = dict(frames=summaries, variants={name: summarize(combined, name) for name in SURFACES},
                  corroborated_gt=summarize(corroborated))
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("frames", nargs="+")
    args = parser.parse_args()
    analyze(args.data, args.checkpoint, args.output, args.frames)
