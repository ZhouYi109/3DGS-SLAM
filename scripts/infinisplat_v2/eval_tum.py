"""Reconstruct fixed-pose InfiniSplat submaps and audit held-out TUM depth."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

START = perf_counter()

import numpy as np
import torch
from PIL import Image

from audit_tum_depth import summarize, totals
from infinisplat.pipeline import Pipeline
from lpipsPyTorch import LPIPS
from run import split_frames, transfer_cameras, write_json
from score_tum_rgbd import load_cloud, rasterization, tensor
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
from utils.image_utils import ImageMetrics


def camera_poses(data):
    extrinsics = read_extrinsics_binary(str(data / "sparse/0/images.bin"))
    poses = {}
    for camera in extrinsics.values():
        view = np.eye(4)
        view[:3, :3] = qvec2rotmat(camera.qvec)
        view[:3, 3] = camera.tvec
        poses[camera.name] = np.linalg.inv(view)
    return poses


def local_cameras(anchors, reference, targets):
    test_poses, residual = transfer_cameras(anchors, reference, targets)
    # The provided-camera path preserves the anchor trajectory up to a similarity.
    span_m = np.linalg.norm(anchors[:, :3, 3] - anchors[0, :3, 3])
    span_local = np.linalg.norm(reference[:, :3, 3] - reference[0, :3, 3])
    scale = float(span_local / span_m)
    if residual > max(1e-6, span_local * 1e-4) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Effective anchor cameras do not preserve the supplied geometry: {residual=}")
    return test_poses, scale, residual


def load_image(path):
    with Image.open(path) as image:
        return np.array(image)


def render(cloud, degree, view, intrinsic, width, height, near=.01):
    return rasterization(**cloud, viewmats=tensor(view)[None], Ks=tensor(intrinsic)[None],
                         width=width, height=height, sh_degree=degree, near_plane=near,
                         packed=True, render_mode="RGB+ED", eps2d=.3)


def measure(gt, valid, predictions, far):
    covered = {name: valid & (alpha >= .5) & torch.isfinite(depth) & (depth > 0)
               for name, (depth, alpha) in predictions.items()}
    common = torch.stack(list(covered.values())).all(dim=0)
    rows = []
    for name, (depth, _) in predictions.items():
        own = covered[name]
        error = (depth - gt).abs()
        parts = {
            "covered": (error, own), "common": (error, common),
            "missing": (far - gt, valid & ~own),
            "all_with_penalty": (torch.where(own, error, far - gt), valid),
        }
        sums = torch.stack([totals(e, m) for e, m in parts.values()]).cpu().tolist()
        row = {f"{key}_{field}": value for key, values in zip(parts, sums, strict=True)
               for field, value in zip(("n", "abs", "sq"), values, strict=True)}
        rows.append(dict(method=name, **row))
    return rows


@torch.inference_mode()
def run(args):
    data = args.data
    protocol = json.loads((data / "protocol.json").read_text())
    training = (data / "train.txt").read_text().splitlines()
    tests = (data / "test.txt").read_text().splitlines()
    if len(training) != protocol["train"] or len(tests) != protocol["test"] or set(training) & set(tests):
        raise ValueError("Invalid TUM split")
    keys, groups, _ = split_frames(training, key_stride=4, views_per_map=4, overlap=1)
    groups = [[training[i] for i in group] for group in groups]
    with (data / "manifest.csv").open(newline="") as stream:
        times = {row["frame"]: float(row["rgb_time"]) for row in csv.DictReader(stream)}
    centers = [np.mean([times[name] for name in group]) for group in groups]
    assignments = [[] for _ in groups]
    for frame in tests:
        nearest = min(range(len(groups)), key=lambda i: abs(times[frame] - centers[i]))
        assignments[nearest].append(frame)

    poses = camera_poses(data)
    intr, = read_intrinsics_binary(str(data / "sparse/0/cameras.bin")).values()
    fx, fy, cx, cy = intr.params
    intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    pipeline = Pipeline.from_pretrained(args.weights)
    metrics = ImageMetrics(LPIPS().cuda().eval())
    args.output.mkdir(parents=True, exist_ok=False)
    mapping_s = test_s = 0.
    maps, predictions = [], {}
    for index, (group, frames) in enumerate(zip(groups, assignments, strict=True)):
        started = perf_counter()
        anchors = np.stack([poses[name] for name in group])
        result = pipeline.reconstruct(
            [data / "images" / name for name in group],
            cameras=dict(c2w=anchors, intrinsics=np.repeat(intrinsic[None], len(group), axis=0)),
            long_side=518, max_views=4, pose_mode="provided", refinement_steps=0,
        )
        splats = {key: value.float().contiguous() for key, value in result["splats"].items()}
        reference = result["c2w"].cpu().numpy()
        targets = np.array([poses[name] for name in frames]).reshape(-1, 4, 4)
        local, scale, residual = local_cameras(anchors, reference, targets)
        cloud = dict(means=splats["means"], quats=splats["quats"], scales=splats["scales"],
                     opacities=splats["opacities"].flatten(), colors=splats["sh"])
        count = len(cloud["means"])
        torch.cuda.synchronize()
        mapping_s += perf_counter() - started
        started = perf_counter()
        for frame, c2w in zip(frames, local, strict=True):
            image, alpha, _ = render(cloud, 0, np.linalg.inv(c2w), intrinsic, intr.width, intr.height, .01 * scale)
            rgb = (image[0, ..., :3].clamp(0, 1) * 255).round().byte()
            color = torch.as_tensor(load_image(data / "images" / frame), device="cuda")
            metrics.add([(rgb.permute(2, 0, 1), color.permute(2, 0, 1))])
            predictions[frame] = ((image[0, ..., 3] / scale).cpu(), alpha[0, ..., 0].cpu())
        test_s += perf_counter() - started
        maps.append(dict(keys=group, tests=frames, gaussians=count, local_units_per_m=scale,
                         camera_fit_rmse_local=residual))
        print(f"Submap {index + 1}/{len(groups)}: {count} Gaussians, {len(frames)} tests, scale {scale:.4f}",
              flush=True)
        del result, splats, cloud

    if set(predictions) != set(tests):
        raise RuntimeError("Incomplete held-out coverage")
    scores = metrics.per_view_scores()
    rgb_rows = {frame: {name: float(values[i]) for name, values in scores.items()}
                for i, frame in enumerate(predictions)}
    started = perf_counter()
    models = {name: load_cloud(Path(path)) for name, path in (pair.split("=", 1) for pair in args.models)}
    near, far = protocol["depth_range"]
    rows = []
    compare_s = perf_counter() - started
    for frame in tests:
        started = perf_counter()
        gt = tensor(load_image(data / "test_depth" / frame).astype("f4")) / protocol["depth_scale"]
        valid = (gt >= near) & (gt <= far)
        prediction = {"infinisplat": tuple(tensor(value) for value in predictions.pop(frame))}
        measure(gt, valid, prediction, far)
        test_s += perf_counter() - started
        started = perf_counter()
        for name, (cloud, degree) in models.items():
            image, alpha, _ = render(cloud, degree, np.linalg.inv(poses[frame]), intrinsic, intr.width, intr.height)
            prediction[name] = (image[0, ..., 3], alpha[0, ..., 0])
        for row in measure(gt, valid, prediction, far):
            if row["method"] == "infinisplat":
                row.update(rgb_rows[frame])
            rows.append(dict(frame=frame, **row))
        compare_s += perf_counter() - started

    report = {}
    for name in ["infinisplat", *models]:
        selected = [row for row in rows if row["method"] == name]
        summed = {key: sum(row[key] for row in selected) for key in selected[0]
                  if key.endswith(("_n", "_abs", "_sq"))}
        stats = {key: summarize(summed, key) for key in ("covered", "common", "all_with_penalty")}
        stats["coverage"] = stats["covered"]["pixels"] / stats["all_with_penalty"]["pixels"]
        stats["fallback_contribution_m"] = summed["missing_abs"] / summed["all_with_penalty_n"]
        report[name] = stats

    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "submaps.json", maps)
    result = dict(train=len(keys), available_train=len(training), test=len(tests), submaps=len(maps),
                  gaussians=sum(item["gaussians"] for item in maps), mapping_s=mapping_s, test_s=test_s,
                  comparison_s=compare_s, wall_s=perf_counter() - START,
                  weights_sha256=pipeline.config["weights_sha256"],
                  rgb={key: float(values.mean()) for key, values in scores.items()}, depth=report)
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", metavar="NAME=PLY", nargs="*")
    run(parser.parse_args())
