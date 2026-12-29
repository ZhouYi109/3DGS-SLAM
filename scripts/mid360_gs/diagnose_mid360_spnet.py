"""Audit near occlusion and far depth support on the frozen E291 MID360 maps."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from gsplat.cuda._wrapper import rasterize_to_pixels

from diagnose_tum_ray_layers import composite, ray_intersections
from score_tum_rgbd import load_cloud, rasterization, tensor
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


def covered(depth, alpha):
    return (alpha >= .5) & np.isfinite(depth) & (depth > 0)


def render_layers(scene, degree, view, k, wh, uv, truth, examples):
    width, height = wh
    rendered, alpha, meta = rasterization(
        **scene, viewmats=view[None], Ks=k[None], width=width, height=height,
        sh_degree=degree, packed=True, render_mode="RGB+ED", eps2d=.3,
    )
    pixels = torch.as_tensor(uv[:, 0] + width * uv[:, 1], device="cuda", dtype=torch.long)
    depth_render = rendered[0, ..., -1].flatten()
    alpha_render = alpha.flatten()
    z_packed = meta["depths"]

    def depth_pass(keep):
        blend, coverage = rasterize_to_pixels(
            meta["means2d"], meta["conics"], z_packed[:, None],
            meta["opacities"].masked_fill(~keep, 0.), width, height, meta["tile_size"],
            meta["isect_offsets"], meta["flatten_ids"], packed=True,
        )
        return blend.flatten() / coverage.flatten().clamp_min(1e-10), coverage.flatten()

    full_ed, full_alpha = depth_pass(torch.ones_like(z_packed, dtype=torch.bool))
    torch.testing.assert_close(full_ed[pixels], depth_render[pixels], atol=.0005, rtol=1e-5)
    torch.testing.assert_close(full_alpha[pixels], alpha_render[pixels], atol=.0001, rtol=1e-5)
    far_ed, far_opacity = depth_pass(z_packed >= 20.)
    _, near_opacity = depth_pass(z_packed < 20.)
    stats = {}
    profiles = {}
    for start in range(0, len(uv), 128):
        end = min(start + 128, len(uv))
        keys = pixels[start:end]
        gt = tensor(truth[start:end])[:, None]
        z, primitive_alpha, _ = ray_intersections(meta, keys, width)
        weights, opacity, depth = composite(z, primitive_alpha)
        near = z < 20.
        front = z < gt - 2.
        true_surface = (z - gt).abs() <= 1.
        far_weights, _, _ = composite(z, primitive_alpha.masked_fill(near, 0.))
        _, after_alpha, after_depth = composite(z, primitive_alpha.masked_fill(front, 0.))
        after_weight = (weights * front).sum(dim=1)
        values = {
            "depth_m": depth_render[keys],
            "alpha": alpha_render[keys],
            "near_weight": near_opacity[keys],
            "front_of_return_weight": after_weight,
            "return_weight": (weights * true_surface).sum(dim=1),
            "far_only_depth_m": far_ed[keys],
            "far_only_alpha": far_opacity[keys],
            "far_only_return_weight": (far_weights * true_surface).sum(dim=1),
            "after_front_depth_m": after_depth,
            "after_front_alpha": after_alpha,
            "trace_depth_difference_m": (depth - depth_render[keys]).abs(),
            "trace_alpha_difference": (opacity - alpha_render[keys]).abs(),
        }
        for name, value in values.items():
            stats.setdefault(name, []).append(value.cpu().numpy())
        for index in examples:
            if not start <= index < end:
                continue
            i = index - start
            support = primitive_alpha[i] > 0
            profiles[index] = {
                "z": z[i, support].cpu().tolist(),
                "alpha": primitive_alpha[i, support].cpu().tolist(),
                "weight": weights[i, support].cpu().tolist(),
                "far_only_weight": far_weights[i, support].cpu().tolist(),
            }
    return {key: np.concatenate(parts) for key, parts in stats.items()}, profiles


def summarize(rows, mask, gate, min_alpha):
    near_depth, near_alpha = {
        "20m": ("far_only_depth_m", "far_only_alpha"),
        "return_minus_2m": ("after_front_depth_m", "after_front_alpha"),
    }[gate]
    truth = rows["truth_m"]
    old, new = rows["off_depth_m"], rows["on_depth_m"]
    old_far, new_far = rows["off_" + near_depth], rows["on_" + near_depth]
    old_visible = rows["off_" + near_alpha] >= min_alpha
    new_visible = rows["on_" + near_alpha] >= min_alpha
    valid = mask & old_visible & new_visible
    square_delta = (new - truth)**2 - (old - truth)**2
    # When both rear layers have support this partitions the observed signed
    # squared-error change exactly into front influence and rear depth change.
    factor = new + old - 2 * truth
    rear_change = new_far - old_far
    front_change = (new - old) - rear_change
    abs_full_delta = abs(new - truth) - abs(old - truth)
    abs_far_delta = abs(new_far - truth) - abs(old_far - truth)
    degraded = mask & (abs_full_delta >= .5)
    front_extra = valid & (abs_full_delta - abs_far_delta >= .5)
    rear_extra = valid & (abs_far_delta >= .5)

    def rmse(d, selected):
        return float(np.sqrt(np.mean((d[selected] - truth[selected])**2))) if selected.any() else None

    return dict(
        rays=int(mask.sum()), net_squared_error_increase_m2=float(square_delta[mask].sum()),
        off_rmse_m=rmse(old, mask), on_rmse_m=rmse(new, mask),
        degraded_by_at_least_half_m=int(degraded.sum()),
        double_rear_support=int(valid.sum()),
        on_rear_lost=int((mask & old_visible & ~new_visible).sum()),
        off_rear_lost=int((mask & ~old_visible & new_visible).sum()),
        paired_rear_full_off_rmse_m=rmse(old, valid), paired_rear_full_on_rmse_m=rmse(new, valid),
        paired_rear_off_rmse_m=rmse(old_far, valid), paired_rear_on_rmse_m=rmse(new_far, valid),
        paired_rear_squared_error_change_m2=float(square_delta[valid].sum()),
        front_component_m2=float((front_change[valid] * factor[valid]).sum()),
        rear_component_m2=float((rear_change[valid] * factor[valid]).sum()),
        no_paired_rear_squared_error_change_m2=float(square_delta[mask & ~valid].sum()),
        degraded_front_only=int((degraded & front_extra & ~rear_extra).sum()),
        degraded_rear_only=int((degraded & rear_extra & ~front_extra).sum()),
        degraded_mixed=int((degraded & front_extra & rear_extra).sum()),
        degraded_unclear=int((degraded & ~(front_extra | rear_extra)).sum()),
    )


@torch.inference_mode()
def main(root, cameras, out):
    start = perf_counter()
    inputs = root / "input"
    models = {mode: load_cloud(root / mode / "map/point_cloud.ply") for mode in ("off", "on")}
    saved = {mode: np.load(root / mode / "test/rays.npz", allow_pickle=False) for mode in models}
    names = (inputs / "test.txt").read_text().splitlines()
    snapshots = {mode: {key: value[key] for key in ("names", "counts", "depth", "alpha")}
                 for mode, value in saved.items()}
    off, on = snapshots["off"], snapshots["on"]
    if any(s["names"].tolist() != names or not np.array_equal(s["counts"], off["counts"])
           for s in snapshots.values()):
        raise ValueError("E291 archived render manifests do not match")
    offsets = np.r_[0, np.cumsum(off["counts"])]
    sparse = cameras / "sparse/0"
    poses = {v.name: v for v in read_extrinsics_binary(str(sparse / "images_fast.bin")).values()}
    intr, = read_intrinsics_binary(str(sparse / "cameras.bin")).values()
    fx, fy, cx, cy = intr.params
    k = tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    ranks, targets = [], []
    for i, frame in enumerate(names):
        with np.load(inputs / "test_depth" / f"{frame}.npz") as sample:
            gt, uv = sample["z"].astype(np.float64), sample["uv"]
        sl = slice(offsets[i], offsets[i + 1])
        off_covered, on_covered = [covered(s["depth"][sl], s["alpha"][sl]) for s in (off, on)]
        far = (gt >= 20) & (gt < 40) & off_covered & on_covered
        missing = ~on_covered
        target = far | missing
        if not target.any():
            continue
        sq_delta = (on["depth"][sl] - gt)**2 - (off["depth"][sl] - gt)**2
        ranks.append((float(sq_delta[far].sum()), frame))
        targets.append((frame, gt[target], uv[target], far[target], missing[target],
                        {mode: {key: s[key][sl][target] for key in ("depth", "alpha")}
                         for mode, s in snapshots.items()}, sq_delta[target]))
    top = [frame for _, frame in sorted(ranks, reverse=True)[:5]]
    out.mkdir(exist_ok=True)
    rows, examples = [], []
    for frame, gt, uv, far, missing, original, sq_delta in targets:
        camera = poses[frame]
        view = torch.eye(4, device="cuda")
        view[:3, :3] = tensor(qvec2rotmat(camera.qvec))
        view[:3, 3] = tensor(camera.tvec)
        selected = list(np.flatnonzero(missing))
        if frame in top:
            worst = np.flatnonzero(far)
            selected.extend(worst[np.argsort(sq_delta[worst])[-3:][::-1]].tolist())
        stat = dict(frame=np.repeat(frame, len(gt)), u=uv[:, 0], v=uv[:, 1], truth_m=gt, far=far, missing=missing)
        profiles = {}
        for mode, (scene, degree) in models.items():
            values, profiles[mode] = render_layers(scene, degree, view, k, (intr.width, intr.height), uv, gt, selected)
            np.testing.assert_allclose(values["depth_m"], original[mode]["depth"], rtol=1e-5, atol=.0005)
            np.testing.assert_allclose(values["alpha"], original[mode]["alpha"], rtol=1e-5, atol=.0001)
            stat.update({f"{mode}_{key}": value.astype(np.float64) for key, value in values.items()})
        for i in selected:
            examples.append({**{key: value[i].item() for key, value in stat.items()},
                             "profiles": {mode: profiles[mode][i] for mode in profiles}})
        rows.append(stat)
    data = {key: np.concatenate([batch[key] for batch in rows]) for key in rows[0]}
    all_far = data["far"]
    top_mask = all_far & np.isin(data["frame"], top)
    diagnostics = dict(
        top_frames={name: summarize(data, all_far & (data["frame"] == name), "20m", .10) for name in top},
        all_far=summarize(data, all_far, "20m", .10),
        top_frames_combined=summarize(data, top_mask, "20m", .10),
        all_far_min_alpha_005=summarize(data, all_far, "20m", .05),
        all_far_min_alpha_020=summarize(data, all_far, "20m", .20),
        all_far_return_relative_gate=summarize(
            data, all_far & (data["off_trace_depth_difference_m"] < .005)
            & (data["on_trace_depth_difference_m"] < .005), "return_minus_2m", .10
        ),
        missing=[{key: v for key, v in item.items() if key != "profiles"} for item in examples if item["missing"]],
        wall_s=perf_counter() - start,
    )
    with (out / "rays.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(data)
        writer.writerows(zip(*data.values(), strict=True))
    (out / "summary.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
    (out / "examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n")
    print(json.dumps(diagnostics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e291", type=Path)
    parser.add_argument("cameras", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.e291, args.cameras, args.output)
