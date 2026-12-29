"""Evaluate RGB and paired held-out camera rays from deskewed MID360 returns."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read_split(data):
    names = (data / "test.txt").read_text().splitlines()
    train = (data / "train.txt").read_text().splitlines()
    protocol = json.loads((data / "protocol.json").read_text())
    if len(names) != protocol["test"] or len(train) != protocol["train"] or set(train) & set(names):
        raise ValueError("Invalid frozen train/test split")
    return train, names


def render(data, cameras, model, output):
    import torch
    from gsplat import rasterization
    from lpipsPyTorch import LPIPS
    from PIL import Image
    from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
    from utils.image_utils import ImageMetrics

    from score_tum_rgbd import load_cloud, tensor

    start = perf_counter()
    train, names = read_split(data)
    sparse = cameras / "sparse/0"
    poses = {v.name: v for v in read_extrinsics_binary(str(sparse / "images_fast.bin")).values()}
    intr, = read_intrinsics_binary(str(sparse / "cameras.bin")).values()
    fx, fy, cx, cy = intr.params
    k = tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    output.mkdir()
    with torch.inference_mode():
        scene, degree = load_cloud(model)
        metric = ImageMetrics(LPIPS().cuda().eval())
        counts, predicted, opacity = [], [], []
        for index, name in enumerate(names):
            pose = poses[name]
            view = torch.eye(4, device="cuda")
            view[:3, :3] = tensor(qvec2rotmat(pose.qvec))
            view[:3, 3] = tensor(pose.tvec)
            rendered, alpha, _ = rasterization(
                **scene, viewmats=view[None], Ks=k, width=intr.width, height=intr.height,
                sh_degree=degree, packed=True, render_mode="RGB+ED", eps2d=.3,
            )
            rgb = (255 * rendered[0, ..., :3].clamp(0, 1)).round().byte()
            with Image.open(data / "images" / name) as image:
                original = torch.as_tensor(np.array(image.convert("RGB")), device="cuda")
            metric.add([(rgb.permute(2, 0, 1), original.permute(2, 0, 1))])
            with np.load(data / "test_depth" / f"{name}.npz", allow_pickle=False) as samples:
                uv = torch.as_tensor(samples["uv"], dtype=torch.long, device="cuda")
            u, v = uv.T
            predicted.append(rendered[0, v, u, 3].cpu().numpy())
            opacity.append(alpha[0, v, u, 0].cpu().numpy())
            counts.append(len(uv))
            if (index + 1) % 40 == 0:
                print(f"Rendered {index + 1}/{len(names)}", flush=True)
        scores = metric.per_view_scores()
        torch.cuda.synchronize()
    np.savez(output / "rays.npz", names=np.asarray(names), counts=counts,
             depth=np.concatenate(predicted), alpha=np.concatenate(opacity))
    rows = [dict(frame=name, measured_rays=counts[i], **{k: float(v[i]) for k, v in scores.items()})
            for i, name in enumerate(names)]
    write_csv(output / "rgb.csv", rows)
    summary = dict(train=len(train), test=len(names), gaussians=len(scene["means"]),
                   render_and_score_s=perf_counter() - start,
                   **{k: float(v.mean()) for k, v in scores.items()})
    write_json(output / "rgb.json", summary)
    print(summary, flush=True)


def summarize_depth(truth, predictions, alpha, threshold):
    covered = {
        mode: (alpha[mode] >= threshold) & np.isfinite(depth) & (depth > 0)
        for mode, depth in predictions.items()
    }
    common = covered["off"] & covered["on"]
    result = dict(measured_rays=len(truth), common_rays=int(common.sum()),
                  common_coverage=float(common.mean()) if len(truth) else None)
    for mode, depth in predictions.items():
        signed = depth[common].astype(np.float64) - truth[common]
        result[mode] = dict(covered_rays=int(covered[mode].sum()),
                            coverage=float(covered[mode].mean()) if len(truth) else None,
                            common_mae_m=float(np.abs(signed).mean()) if len(signed) else None,
                            common_rmse_m=float(np.sqrt(np.mean(signed**2))) if len(signed) else None)
    return result


def audit(data, out):
    start = perf_counter()
    _, names = read_split(data)
    measured = []
    for name in names:
        with np.load(data / "test_depth" / f"{name}.npz", allow_pickle=False) as rays:
            measured.append(rays["z"])
    offsets = np.r_[0, np.cumsum([len(z) for z in measured])]
    truth = np.concatenate(measured)
    predictions, alpha, rgb, timing = {}, {}, {}, {}
    for mode in ("off", "on"):
        branch = out / mode
        with np.load(branch / "test/rays.npz", allow_pickle=False) as source:
            if source["names"].tolist() != names or not np.array_equal(source["counts"], np.diff(offsets)):
                raise ValueError(f"Sample manifest differs for {mode}")
            predictions[mode], alpha[mode] = source["depth"], source["alpha"]
        rgb[mode] = json.loads((branch / "test/rgb.json").read_text())
        timing[mode] = dict(train_s=float((branch / "train.seconds").read_text()),
                            test_s=float((branch / "test.seconds").read_text()),
                            total_s=float((out / f"{mode}.seconds").read_text()))
    overall = summarize_depth(truth, predictions, alpha, .5)
    per_frame = []
    for i, name in enumerate(names):
        window = slice(offsets[i], offsets[i + 1])
        stats = summarize_depth(measured[i], {k: v[window] for k, v in predictions.items()},
                                {k: v[window] for k, v in alpha.items()}, .5)
        row = dict(frame=name, measured_rays=stats["measured_rays"], common_rays=stats["common_rays"])
        for mode in predictions:
            row.update({f"{mode}_{key}": value for key, value in stats[mode].items()})
        per_frame.append(row)
    stratified = {}
    for lo, hi in [(1, 5), (5, 10), (10, 20), (20, 40)]:
        mask = (truth >= lo) & (truth < hi)
        stratified[f"{lo}-{hi}m"] = summarize_depth(
            truth[mask], {k: v[mask] for k, v in predictions.items()}, {k: v[mask] for k, v in alpha.items()}, .5
        )
    write_csv(out / "paired-depth.csv", per_frame)
    stats = dict(rgb=rgb, timing=timing, alpha_05=overall,
                 alpha_085=summarize_depth(truth, predictions, alpha, .85),
                 depth_ranges_alpha_05=stratified,
                 frames_on_lower_mae=sum(row["common_rays"] > 0 and row["on_common_mae_m"] < row["off_common_mae_m"]
                                         for row in per_frame),
                 frames_on_lower_rmse=sum(row["common_rays"] > 0 and row["on_common_rmse_m"] < row["off_common_rmse_m"]
                                          for row in per_frame),
                 audit_s=perf_counter() - start)
    write_json(out / "summary.json", stats)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    renderer = sub.add_parser("render")
    for arg in ["data", "cameras", "model", "output"]:
        renderer.add_argument(arg, type=Path)
    auditor = sub.add_parser("audit")
    auditor.add_argument("data", type=Path)
    auditor.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.operation == "render":
        render(args.data, args.cameras, args.model, args.output)
    else:
        audit(args.data, args.output)
