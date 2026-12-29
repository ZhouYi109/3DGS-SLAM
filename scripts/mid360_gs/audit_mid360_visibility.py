"""Audit camera and approximate LiDAR visibility with independent scan support."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ruamel.yaml import YAML
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

from prepare_mid360_deskewed import HEADER, body_points, project
from score_mid360_lidar import read_split


UNKNOWN, SUPPORTED, OCCLUDED = 0, 1, 2


def interpolate_depth(world, endpoints, origin, rotation, focal, radius):
    """Interpolate a nearby, depth-continuous triangle from measured returns."""
    cam = (world - origin) @ rotation
    query = (endpoints - origin) @ rotation
    cam = cam[cam[:, 2] > .5]
    xy = cam[:, :2] / cam[:, 2, None] * focal
    valid_query = query[:, 2] > .5
    pixels = query[valid_query, :2] / query[valid_query, 2, None] * focal
    # Select the closest return within each quarter pixel before triangulation.
    order = np.argsort(cam[:, 2], kind="stable")
    _, first = np.unique(np.rint(xy[order] * 4).astype(np.int32), axis=0, return_index=True)
    keep = order[first]
    tri = Delaunay(xy[keep])
    ids = tri.find_simplex(pixels)
    inside = ids >= 0
    transforms = tri.transform[ids[inside]]
    points = pixels[inside]
    coords = np.einsum("nij,nj->ni", transforms[:, :2], points - transforms[:, 2])
    coords = np.column_stack((coords, 1 - coords.sum(axis=1)))
    vertices = keep[tri.simplices[ids[inside]]]
    depth = cam[vertices, 2]
    xy_offset = np.linalg.norm(xy[vertices] - points[:, None, :], axis=2)
    good_depth = np.ptp(depth, axis=1) <= np.maximum(.20, .04 * depth.min(axis=1))
    surface = 1 / (coords / depth).sum(axis=1)
    depth_result = np.full(len(query), np.nan)
    largest_offset = np.full(len(query), np.inf)
    result_indices = np.flatnonzero(valid_query)[inside][good_depth]
    depth_result[result_indices] = surface[good_depth]
    largest_offset[result_indices] = xy_offset[good_depth].max(axis=1)
    return np.where(largest_offset[None] <= np.asarray(radius)[:, None], depth_result, np.nan), query[:, 2]


def classify(surfaces, target):
    """Require agreement between disjoint scans on either side of the target."""
    a, b = surfaces
    same_band = np.maximum(.15, .025 * target)
    gap = np.maximum(.30, .03 * target)
    close = np.maximum(np.abs(a - target), np.abs(b - target)) <= same_band
    front = (np.maximum(a, b) < target - gap) & (np.abs(a-b) < np.maximum(.20, .04 * np.minimum(a,b)))
    return np.where(close, SUPPORTED, np.where(front, OCCLUDED, UNKNOWN)).astype(np.uint8)


def audit(cameras, data, frontend, output, radius):
    start = perf_counter()
    train, test = map(set, read_split(data))
    names = (cameras / "frames.txt").read_text().splitlines()
    body = np.loadtxt(frontend / "mid360-qvaD37Ef/imu.tum")
    replay = np.loadtxt(frontend / "E060/pcd/lidar_poses.txt")
    if len(names) != len(body) or not np.array_equal(body[:, 0], replay[:, 0]):
        raise ValueError("FAST-LIVO2 pose manifest mismatch")
    params = YAML(typ="safe").load((frontend / "E060/params.yaml").read_text())
    extrinsic = params["extrin_calib"]["extrinsic_T"]
    body_rot = Rotation.from_quat(body[:, 4:])
    lidar_origin = body[:, 1:4] + body_rot.apply(np.broadcast_to(extrinsic, (len(body), 3)))
    intr = tuple(map(float, (cameras / "intrinsics.txt").read_text().split()))
    focal = np.array(intr[2:4])
    indices = np.array([i for i, name in enumerate(names) if name in train])

    @lru_cache(maxsize=24)
    def scan(i):
        return body_points(frontend / "E060/pcd" / f"{body[i, 0]:.6f}.pcd")

    @lru_cache(maxsize=24)
    def world_scan(i):
        return body_rot[i].apply(scan(i)) + body[i, 1:4]

    rows = dict(frame=[], uv=[], z=[], camera=[], lidar_end=[], lidar_start=[],
                lidar_mid=[], baseline=[], lidar_shift=[], ranges=[])
    offsets = []
    for i, name in enumerate(names):
        if name not in test:
            continue
        with (cameras / "fast" / (name + ".bin")).open("rb") as stream:
            *pose, _ = HEADER.unpack(stream.read(HEADER.size))
        points, uv, z = project(scan(i), body[i], pose, intr)
        with np.load(data / "test_depth" / (name + ".npz")) as observed:
            if not np.array_equal(uv, observed["uv"]) or not np.array_equal(z.astype("<f4"), observed["z"]):
                raise ValueError(f"Archived evaluation projection mismatch for {name}")
        cam_origin, rotation = np.array(pose[1:4]), Rotation.from_quat(pose[4:8]).as_matrix()
        prev = max(i-1, 0)
        span = np.linalg.norm(lidar_origin[i] - lidar_origin[prev])
        centers = dict(camera=cam_origin, lidar_end=lidar_origin[i], lidar_start=lidar_origin[prev],
                       lidar_mid=(lidar_origin[i]+lidar_origin[prev])*.5)
        side_a = indices[indices < i][-2:]
        side_b = indices[indices > i][:2]
        groups = [np.concatenate([world_scan(j) for j in side]) for side in (side_a, side_b)
                  if len(side) == 2 and np.max(np.abs(body[side, 0] - body[i, 0])) < .35]
        for label, origin in centers.items():
            if len(groups) < 2:
                result = np.zeros((len(radius), len(z)), dtype=np.uint8)
            else:
                left, target = interpolate_depth(groups[0], points, origin, rotation, focal, radius)
                right, _ = interpolate_depth(groups[1], points, origin, rotation, focal, radius)
                result = classify((left, right), target[None])
            rows[label].append(result)
        rows["frame"].append(np.full(len(z), len(offsets), dtype=np.int16))
        rows["uv"].append(uv)
        rows["z"].append(z.astype("<f4"))
        rows["baseline"].append(np.linalg.norm(cam_origin-lidar_origin[i]))
        rows["lidar_shift"].append(span)
        rows["ranges"].append(np.linalg.norm(points-lidar_origin[i], axis=1))
        offsets.append(name)
    if offsets != (data / "test.txt").read_text().splitlines():
        raise ValueError("Held-out order mismatch")
    output.mkdir(parents=True, exist_ok=False)
    arrays = {k: np.concatenate(v, axis=-1 if k in centers else 0) for k, v in rows.items()
              if k not in ("baseline", "lidar_shift")}
    np.savez_compressed(output / "visibility.npz", names=offsets, radius=radius, **arrays)
    summary = dict(frames=len(offsets), rays=len(arrays["z"]), radius=radius,
                   baseline_m=rows["baseline"], lidar_shift_m=rows["lidar_shift"],
                   runtime_s=perf_counter()-start)
    (output / "run.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cameras", "data", "frontend", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--radius", type=int, nargs="+", default=(2, 4, 6, 8, 12, 16, 24))
    args = parser.parse_args()
    if any(r <= 0 for r in args.radius) or len(args.radius) != len(set(args.radius)):
        parser.error("Use distinct positive pixel radii")
    audit(args.cameras, args.data, args.frontend, args.output, args.radius)
