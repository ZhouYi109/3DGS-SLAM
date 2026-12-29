"""Build isolated training packets and test depth from native FAST-LIVO2 E060 scans."""

import argparse
import csv
import json
import struct
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


HEADER = struct.Struct("<8di")
DEPTH_RANGE = (1.0, 40.0)


def body_points(path):
    header, data = path.read_bytes().split(b"DATA binary\n", 1)
    if b"FIELDS x y z intensity normal_x normal_y normal_z curvature" not in header:
        raise ValueError(f"Unexpected FAST-LIVO2 point format: {path}")
    return np.frombuffer(data, "<f4").reshape(-1, 8)[:, :3]


def project(scan, body_pose, camera_pose, intrinsics):
    width, height, fx, fy, cx, cy = intrinsics
    world = Rotation.from_quat(body_pose[4:]).apply(scan) + body_pose[1:4]
    camera = (world - camera_pose[1:4]) @ Rotation.from_quat(camera_pose[4:8]).as_matrix()
    z = camera[:, 2]
    visible = np.isfinite(camera).all(axis=1) & (z > DEPTH_RANGE[0]) & (z < DEPTH_RANGE[1])
    world, camera, z = world[visible], camera[visible], z[visible]
    pixels = np.floor(camera[:, :2] / z[:, None] * [fx, fy] + [cx, cy]).astype(np.int32)
    inside = (pixels >= 0).all(axis=1) & (pixels < [width, height]).all(axis=1)
    world, pixels, z = world[inside], pixels[inside], z[inside]
    # The closest measured return is the surface target for a camera ray.
    order = np.argsort(z, kind="stable")
    flat = pixels[order, 0] + int(width) * pixels[order, 1]
    keep = order[np.unique(flat, return_index=True)[1]]
    return world[keep], pixels[keep], z[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="MID360 E038 directory")
    parser.add_argument("frontend", type=Path, help="FAST-LIVO2 runs directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    data, out = args.data.resolve(), args.output.resolve()
    names = (data / "frames.txt").read_text().splitlines()
    train = (data / "train.txt").read_text().splitlines()
    test = (data / "test.txt").read_text().splitlines()
    if len(names) != 1323 or train != [n for i, n in enumerate(names) if i % 8] or test != names[::8]:
        raise ValueError("The frozen E038 split has changed")
    test_names = set(test)
    intrinsics = tuple(map(float, (data / "intrinsics.txt").read_text().split()))
    width, height = map(int, intrinsics[:2])
    body = np.loadtxt(args.frontend / "mid360-qvaD37Ef/imu.tum")
    pcd_dir = args.frontend / "E060/pcd"
    replay = np.loadtxt(pcd_dir / "lidar_poses.txt")
    if body.shape != (len(names), 8) or not np.array_equal(body[:, 0], replay[:, 0]):
        raise ValueError("E060 scan timestamps must match the original FAST-LIVO2 track")
    with (data.parent / "E038-raw/frames.csv").open(newline="") as stream:
        stamps = {r["file"]: int(r["stamp_ns"]) * 1e-9 + .0004 for r in csv.DictReader(stream)}
    if np.max(np.abs(body[:, 0] - [stamps[name] for name in names])) >= 1e-6:
        raise ValueError("Deskewed scan manifest and E038 camera times do not match")

    out.mkdir(parents=True)
    for name in ["images", "train.txt", "test.txt", "intrinsics.txt"]:
        (out / name).symlink_to(data / name)
    (out / "training_packets").mkdir()
    (out / "test_depth").mkdir()
    native = out / "native"
    native.mkdir()
    (native / "frames.txt").symlink_to(out / "train.txt")
    (native / "images").symlink_to(out / "images")
    (native / "fast").symlink_to(out / "training_packets")
    rows = []
    for name, body_pose in zip(names, body, strict=True):
        # Reuse the original FAST optical pose; only the measured point source changes.
        with (data / "fast" / f"{name}.bin").open("rb") as stream:
            *pose, _ = HEADER.unpack(stream.read(HEADER.size))
        if abs(pose[0] - body_pose[0]) >= 1e-6:
            raise ValueError(f"Camera/scan mismatch for {name}")
        scan = body_points(pcd_dir / f"{body_pose[0]:.6f}.pcd")
        world, pixels, z = project(scan, body_pose, pose, intrinsics)
        if not len(z):
            raise ValueError(f"No measured camera rays for {name}")
        if name in test_names:
            np.savez(out / "test_depth" / f"{name}.npz", uv=pixels, z=z.astype("<f4"))
        else:
            with Image.open(data / "images" / name) as image:
                if image.size != (width, height):
                    raise ValueError(f"Invalid camera image size: {name}")
                u, v = pixels.T
                rgb = np.asarray(image.convert("RGB"))[v, u]
            with (out / "training_packets" / f"{name}.bin").open("wb") as stream:
                stream.write(HEADER.pack(*pose, len(z)))
                np.column_stack([world, rgb, pixels, z]).astype("<f4").tofile(stream)
        rows.append(dict(frame=name, split="test" if name in test_names else "train",
                         timestamp=float(body_pose[0]), raw_points=len(scan), camera_rays=len(z)))

    with (out / "scans.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(train=len(train), test=len(test), depth_range_m=DEPTH_RANGE,
                   projected_train_rays=sum(r["camera_rays"] for r in rows if r["split"] == "train"),
                   projected_test_rays=sum(r["camera_rays"] for r in rows if r["split"] == "test"),
                   max_original_replay_body_center_delta_m=float(np.linalg.norm(body[:, 1:4] - replay[:, 1:4], axis=1).max()),
                   prepare_s=perf_counter() - start)
    (out / "protocol.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
