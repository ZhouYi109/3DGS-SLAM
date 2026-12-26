"""Build and evaluate independent four-view InfiniSplat v2 submaps."""

import argparse
import csv
import json
import struct
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def split_frames(names):
    keys = list(range(0, len(names), 4))
    if len(keys) < 4:
        raise ValueError("At least four keyframes are required")
    groups = [keys[start:start + 4] for start in range(0, len(keys), 4)]
    groups[-1] = keys[-4:]
    centers = [np.mean(group) for group in groups]
    tests = [index for index in range(len(names)) if index % 4]
    assignments = [[] for _ in groups]
    for index in tests:
        nearest = min(range(len(groups)), key=lambda group: abs(index - centers[group]))
        assignments[nearest].append(index)
    return keys, groups, assignments


def read_fast_cameras(data, names):
    sparse = data / "sparse/0"
    count, camera_id, model, width, height, fx, fy, cx, cy = struct.unpack(
        "<QiiQQdddd", (sparse / "cameras.bin").read_bytes()
    )
    if count != 1 or model != 1 or min(width, height, fx, fy) <= 0:
        raise ValueError("Expected one calibrated PINHOLE camera")
    intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    poses = {}
    with (sparse / "images_fast.bin").open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        for _ in range(count):
            _, qw, qx, qy, qz, x, y, z, image_camera = struct.unpack(
                "<i7di", stream.read(64)
            )
            name = bytearray()
            while (byte := stream.read(1)) != b"\0":
                if not byte:
                    raise EOFError("Unterminated image name")
                name.extend(byte)
            if image_camera != camera_id:
                raise ValueError("Unexpected camera ID")
            w2c = np.eye(4)
            w2c[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            w2c[:3, 3] = [x, y, z]
            poses[name.decode()] = np.linalg.inv(w2c)
            points, = struct.unpack("<Q", stream.read(8))
            stream.seek(24 * points, 1)
    return np.stack([poses[name] for name in names]), intrinsic


def transfer_cameras(source, reference, cameras):
    """Express independently predicted camera poses in one submap's gauge."""
    rotations = reference[:, :3, :3] @ source[:, :3, :3].transpose(0, 2, 1)
    rotation = Rotation.from_matrix(rotations).mean().as_matrix()
    src = source[:, :3, 3] @ rotation.T
    dst = reference[:, :3, 3]
    centered = src - src.mean(axis=0)
    variance = np.sum(centered ** 2)
    if variance < 1e-12:
        raise ValueError("Unobservable translation scale")
    scale = np.sum(centered * (dst - dst.mean(axis=0))) / variance
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid anchor translation scale")
    translation = dst.mean(axis=0) - scale * src.mean(axis=0)
    cameras = cameras.copy()
    cameras[:, :3, :3] = rotation @ cameras[:, :3, :3]
    cameras[:, :3, 3] = scale * (cameras[:, :3, 3] @ rotation.T) + translation
    residual = np.sqrt(np.mean(np.sum((scale * src + translation - dst) ** 2, axis=1)))
    return cameras, float(residual)


def interpolate_cameras(anchors, targets, reference):
    times = np.clip(targets, anchors[0], anchors[-1])
    cameras = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    cameras[:, :3, :3] = Slerp(anchors, Rotation.from_matrix(reference[:, :3, :3]))(
        times
    ).as_matrix()
    for dim in range(3):
        cameras[:, dim, 3] = np.interp(times, anchors, reference[:, dim, 3])
    return cameras


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args, wall_start):
    import torch
    from PIL import Image
    from gsplat import rasterization
    from infinisplat.pipeline import Pipeline, prepare_images
    from lpipsPyTorch import LPIPS
    from utils.image_utils import ImageMetrics

    names = (args.data / "frames.txt").read_text().splitlines()
    if len(set(names)) != len(names):
        raise ValueError("Duplicate frame names")
    keys, groups, assignments = split_frames(names)
    paths = [args.data / "images" / name for name in names]
    poses, intrinsic = read_fast_cameras(args.data, names) if args.mode == "fast" else (None, None)
    args.output.mkdir(parents=True, exist_ok=True)
    renders = args.output / "render"
    renders.mkdir(exist_ok=True)
    plan = [
        {"submap": index, "keys": [names[key] for key in anchors],
         "tests": [names[test] for test in targets]}
        for index, (anchors, targets) in enumerate(zip(groups, assignments, strict=True))
    ]
    manifest = {"mode": args.mode, "keyframes": [names[key] for key in keys],
                "submaps": plan, "long_side": args.long_side, "refinement_steps": 0}
    manifest_path = args.output / "protocol.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Output directory contains a different experiment protocol")
    write_json(manifest_path, manifest)
    pipeline = Pipeline.from_pretrained(args.weights)
    lpips = LPIPS().cuda().eval()
    pose_mode = "provided" if args.mode == "fast" else "da3-pose"
    device = pipeline.device
    torch.cuda.synchronize()
    setup = time.perf_counter() - wall_start
    summaries = []
    for index, (anchors, targets) in enumerate(zip(groups, assignments, strict=True)):
        if args.maps and index >= args.maps:
            break
        out = args.output / f"submap-{index:03}"
        out.mkdir(exist_ok=True)
        done = out / "metrics.json"
        if done.exists():
            summaries.append(json.loads(done.read_text()))
            continue
        map_start = time.perf_counter()
        key_paths = [paths[key] for key in anchors]
        calibration = None
        if poses is not None:
            calibration = {"c2w": poses[anchors], "intrinsics": np.repeat(intrinsic[None], 4, axis=0)}
        result = pipeline.reconstruct(
            key_paths, cameras=calibration, long_side=args.long_side, max_views=4,
            pose_mode=pose_mode, refinement_steps=0,
        )
        splats = {key: value.float().contiguous() for key, value in result["splats"].items()}
        reference = result["c2w"].cpu().numpy()
        torch.cuda.synchronize()
        mapping = time.perf_counter() - map_start
        np.savez(
            out / "scene.npz", **{key: value.cpu().numpy() for key, value in splats.items()},
            c2w=reference, intrinsics=result["intrinsics"].cpu().numpy(),
        )
        scored = []
        all_poses, all_intrinsics = [], []
        eval_start = time.perf_counter()
        metrics = ImageMetrics(lpips)
        start = 0
        batch = args.pose_batch
        while start < len(targets):
            ids = targets[start:start + batch]
            images = [paths[test] for test in ids]
            fallback = False
            if poses is not None:
                matrix = np.repeat(intrinsic[None], len(ids) + 1, axis=0)
                pixels, test_k, _ = prepare_images(
                    [key_paths[0], *images], args.long_side, matrix, max_views=50
                )
                test_poses, residual = transfer_cameras(poses[anchors], reference, poses[ids])
                pixels, test_k = pixels[0, 1:], test_k[1:]
            else:
                pixels, _, _ = prepare_images([*key_paths, *images], args.long_side, max_views=50)
                try:
                    estimated, estimated_k = pipeline.model.predict_cameras(pixels.to(device))
                except torch.cuda.OutOfMemoryError:
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
                    torch.cuda.empty_cache()
                    continue
                estimated = estimated[0].cpu().numpy()
                test_k = estimated_k[0, 4:].cpu().numpy()
                pixels = pixels[0, 4:]
                if not np.isfinite(estimated).all():
                    raise ValueError("Non-finite predicted cameras")
                try:
                    test_poses, residual = transfer_cameras(estimated[:4], reference, estimated[4:])
                except ValueError:
                    test_poses = interpolate_cameras(anchors, ids, reference)
                    residual, fallback = None, True
            if not np.isfinite(test_k).all() or (test_k[:, (0, 1), (0, 1)] <= 0).any():
                raise ValueError("Invalid test image intrinsics")
            height, width = pixels.shape[-2:]
            view = torch.as_tensor(np.linalg.inv(test_poses), device=device, dtype=torch.float32)
            k = torch.as_tensor(test_k, device=device, dtype=torch.float32)
            with torch.inference_mode():
                rgb, _, _ = rasterization(
                    means=splats["means"], quats=splats["quats"], scales=splats["scales"],
                    opacities=splats["opacities"].reshape(-1), colors=splats["sh"],
                    viewmats=view, Ks=k, width=width, height=height, sh_degree=0, eps2d=.01,
                    packed=True, rasterize_mode="classic", camera_model="pinhole", render_mode="RGB",
                )
                if not torch.isfinite(rgb).all():
                    raise ValueError("Non-finite rendered image")
                prediction = rgb.clamp(0, 1).mul(255).round().to(torch.uint8)
                truth = pixels.to(device).mul(255).round().to(torch.uint8)
                metrics.add(zip(prediction.permute(0, 3, 1, 2), truth, strict=True))
            for test, color in zip(ids, prediction.cpu().numpy(), strict=True):
                Image.fromarray(color).save(renders / names[test], compress_level=1)
                scored.append({"image": names[test], "submap": index,
                               "anchor_center_rmse": residual, "fallback": fallback})
            all_poses.extend(test_poses)
            all_intrinsics.extend(test_k)
            start += len(ids)
        vectors = metrics.per_view_scores()
        for name, vector in vectors.items():
            for row, score in zip(scored, vector.tolist(), strict=True):
                row[name] = score
        np.savez(out / "test_cameras.npz", image=[names[test] for test in targets],
                 c2w=all_poses, intrinsics=all_intrinsics)
        test_time = time.perf_counter() - eval_start
        summary = {"submap": index, "mapping_s": mapping, "test_s": test_time,
                   "wall_s": time.perf_counter() - map_start, "gaussians": len(splats["means"]),
                   "processed_wh": [width, height], "rows": scored}
        write_json(done, summary)
        summaries.append(summary)
        print(f"{args.mode} {index + 1}/{len(groups)}: {summary['gaussians']} Gaussians, "
              f"{len(scored)} tests, {mapping:.3f}s map, {test_time:.3f}s test", flush=True)
        del result, splats, metrics
    rows = sorted((row for item in summaries for row in item["rows"]), key=lambda row: row["image"])
    if not args.maps and [row["image"] for row in rows] != sorted(
        names[test] for targets in assignments for test in targets
    ):
        raise ValueError("Test renders do not cover the prescribed split")
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = [item["gaussians"] for item in summaries]
    result = {
        "mode": args.mode, "keyframes": len({key for group in groups[:len(counts)] for key in group}),
        "tests": len(rows), "submaps": len(counts), "processed_wh": summaries[0]["processed_wh"],
        "weights_sha256": pipeline.config["weights_sha256"],
        "mapping_s": sum(item["mapping_s"] for item in summaries),
        "test_s": sum(item["test_s"] for item in summaries),
        "gaussians": sum(counts), "gaussians_per_submap": counts,
        "test_pose_fallbacks": sum(row["fallback"] for row in rows),
        **{key: float(np.mean([row[key] for row in rows])) for key in ("PSNR", "SSIM", "LPIPS")},
        "setup_s": setup, "wall_s": time.perf_counter() - wall_start,
    }
    write_json(args.output / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fast", "self"))
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--long-side", type=int, default=518)
    parser.add_argument("--pose-batch", type=int, default=4)
    parser.add_argument("--maps", type=int, help="Limit submaps for a smoke test")
    run(parser.parse_args(), time.perf_counter())
