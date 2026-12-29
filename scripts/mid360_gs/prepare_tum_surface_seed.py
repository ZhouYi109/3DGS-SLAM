"""Fuse training-only SPNet depth with measured RGB-D points for InstantGS."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scene.dataset_readers import fetch_ply, store_ply
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


def project_support(points, camera, depth, intrinsics):
    fx, fy, cx, cy = intrinsics
    x, y, z = (points @ qvec2rotmat(camera.qvec).T + camera.tvec).T
    ids = np.flatnonzero(z > 0)
    u = np.floor(fx * x[ids] / z[ids] + cx).astype(np.intp)
    v = np.floor(fy * y[ids] / z[ids] + cy).astype(np.intp)
    inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    ids = ids[inside]
    target = depth[v[inside], u[inside]]
    # Use a metric tolerance that grows with range, and ignore occluded predictions.
    return ids[np.isfinite(target) & (np.abs(target - z[ids]) <= .025 + .01 * z[ids])]


def estimate_shapes(points):
    distance, indices = cKDTree(points).query(points, k=16, workers=4)
    patch = points[indices]
    patch -= patch.mean(axis=1, keepdims=True)
    covariance = patch.transpose(0, 2, 1) @ patch / patch.shape[1]
    variance, axes = np.linalg.eigh(covariance)
    planar = ((variance[:, 0] <= .15 * variance[:, 1])
              & (variance[:, 1] >= .18 * variance[:, 2])
              & (distance[:, -1] <= .12))
    # The third axis is the normal, with a right-handed tangent frame.
    frame = axes[:, :, [2, 1, 0]].copy()
    frame[:, :, 0] = np.cross(frame[:, :, 1], frame[:, :, 2])
    rotation = Rotation.from_matrix(frame).as_quat()
    return planar, rotation[:, [3, 0, 1, 2]], np.sqrt(variance.clip(min=0))


def write_seed(data, output, xyz, rgb):
    started = perf_counter()
    planar, rotation, spread = estimate_shapes(xyz)
    shape_s = perf_counter() - started
    sparse = data / "sparse/0"
    new_sparse = output / "sparse/0"
    new_sparse.mkdir(parents=True)
    for name in ("cameras.bin", "images.bin"):
        (new_sparse / name).symlink_to((sparse / name).resolve())
    (output / "images").symlink_to((data / "images").resolve())
    if rgb is None:
        (new_sparse / "points3D.ply").symlink_to((sparse / "points3D.ply").resolve())
    else:
        store_ply(new_sparse / "points3D.ply", xyz, rgb)
    np.savez(output / "surface.npz", xyz=xyz, planar=planar, rotation=rotation, spread=spread)
    return int(planar.sum()), shape_s


def prepare_measured(data, output):
    started = perf_counter()
    measured = fetch_ply(str(data / "sparse/0/points3D.ply")).points
    planar, shape_s = write_seed(data, output, measured, rgb=None)
    info = dict(spnet_frames=0, measured_seeds=len(measured), planar_seeds=planar,
                shape_s=shape_s, wall_s=perf_counter() - started)
    (output / "seed.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def prepare(data, predictions, output, voxel_m=.025):
    started = perf_counter()
    train = (data / "train.txt").read_text().splitlines()
    test = (data / "test.txt").read_text().splitlines()
    sparse = data / "sparse/0"
    cameras = {view.name: view for view in read_extrinsics_binary(str(sparse / "images.bin")).values()}
    camera, = read_intrinsics_binary(str(sparse / "cameras.bin")).values()
    if sorted(cameras)[::8] != test or sorted(set(cameras) - set(test)) != train:
        raise ValueError("InstantGS camera split differs from the frozen TUM lists")
    meta = json.loads((predictions / "summary.json").read_text())
    named_depths = [(i, name) for i, name in enumerate(train) if (predictions / f"{i:04d}.f32").is_file()]
    if [name for _, name in named_depths] != [row["frame"] for row in meta["frames"]] or len(named_depths) < 3:
        raise ValueError("SPNet cache does not match the training frame list")
    depth = [np.fromfile(predictions / f"{i:04d}.f32", dtype="<f4").reshape(camera.height, camera.width)
             for i, _ in named_depths]
    near, far = json.loads((data / "protocol.json").read_text())["depth_range"]
    fx, fy, cx, cy = camera.params
    u, v = np.meshgrid(np.arange(2, camera.width, 8), np.arange(2, camera.height, 8))
    measured = fetch_ply(str(sparse / "points3D.ply"))
    points = [measured.points]
    colors = [(measured.colors * 255).round().astype(np.uint8)]
    valid_candidates = 0
    for row, (_, name) in enumerate(named_depths):
        z = depth[row][v, u]
        valid = (near <= z) & (z <= far)
        x, y, z = u[valid], v[valid], z[valid]
        camera_points = np.column_stack(((x + .5 - cx) * z / fx, (y + .5 - cy) * z / fy, z))
        pose = cameras[name]
        world = (camera_points - pose.tvec) @ qvec2rotmat(pose.qvec)
        support = np.zeros(len(world), dtype=np.uint8)
        for other in range(max(0, row - 1), min(len(depth), row + 2)):
            if other != row:
                support[project_support(world, cameras[named_depths[other][1]], depth[other], camera.params)] += 1
        keep = support >= 1
        valid_candidates += len(world)
        with Image.open(data / "images" / name) as image:
            rgb = np.asarray(image.convert("RGB"))
        points.append(world[keep].astype(np.float32))
        colors.append(rgb[y[keep], x[keep]])

    all_points = np.concatenate(points)
    voxels = np.floor(all_points / voxel_m).astype(np.int32)
    _, keep = np.unique(voxels, axis=0, return_index=True)
    xyz = all_points[keep]
    if np.count_nonzero(keep < len(measured.points)) != len(measured.points):
        raise ValueError("The fused seed must retain every measured seed point")
    rgb = np.concatenate(colors)[keep]
    geometry_s = perf_counter() - started
    planar, shape_s = write_seed(data, output, xyz, rgb)
    init_info = dict(
        spnet_frames=len(depth), measured_seeds=len(measured.points), candidates=valid_candidates,
        supported_candidates=len(all_points) - len(measured.points),
        fused_seeds=len(xyz), planar_seeds=planar,
        fusion_s=geometry_s, shape_s=shape_s, wall_s=perf_counter() - started,
    )
    (output / "seed.json").write_text(json.dumps(init_info, indent=2) + "\n")
    print(init_info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("predictions", type=Path, nargs="?", help="omit to initialize from measured points only")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.predictions is None:
        prepare_measured(args.data, args.output)
    else:
        prepare(args.data, args.predictions, args.output)
