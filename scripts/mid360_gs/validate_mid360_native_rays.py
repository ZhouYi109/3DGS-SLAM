"""Verify FAST-LIVO2 per-return provenance and prepare frozen-pose native rays."""
import argparse
from collections import deque
from itertools import chain
import json
from pathlib import Path
import struct
from time import perf_counter

import numpy as np
from rosbags.rosbag1 import Reader
from scipy.spatial.transform import Rotation

from prepare_mid360_deskewed import body_points, HEADER


RAY_HEADER = struct.Struct("<8sddQ")
RAW_POINT = np.dtype([("offset", "<u4"), ("raw", "<f4", 3), ("attr", "u1", 3)])


def read_rays(path):
    with path.open("rb") as handle:
        magic, begin, end, n = RAY_HEADER.unpack(handle.read(RAY_HEADER.size))
        packed = np.fromfile(handle, "<f8")
    if magic != b"LVORAY01" or packed.size != n*10 or not begin < end:
        raise ValueError(f"Invalid deskewed LiDAR export {path}")
    return begin, end, packed.reshape(n, 10)


def raw_packets(path):
    with Reader(path) as bag:
        connections = [c for c in bag.connections if c.topic == "/livox/lidar"]
        if not connections:
            raise ValueError("No Livox packets in original bag")
        for _, _, msg in bag.messages(connections=connections):
            offset = 16 + struct.unpack_from("<I", msg, 12)[0]
            stamp, count = struct.unpack_from("<QI", msg, offset)
            points = np.frombuffer(msg, dtype=RAW_POINT, offset=offset+20)
            if len(points) != count or not len(points):
                raise ValueError("Unexpected Livox message size")
            ns = points["offset"].astype(np.int64) + stamp
            if np.any(np.diff(ns) < 0):
                raise ValueError("Raw firing times within packet are out of order")
            yield ns, points["raw"], points["attr"]


def verify_raw(packets, pending, active, begin, end, records, tolerance_ns):
    base = int(begin)
    origin = base * 10**9
    start_ns = origin + round((begin-base)*1e9)
    end_ns = origin + round((end-base)*1e9)
    while active and active[0][0][-1] < start_ns - tolerance_ns:
        active.popleft()
    while pending is not None and pending[0][0] <= end_ns+tolerance_ns:
        if pending[0][-1] >= start_ns-tolerance_ns:
            active.append(pending)
        pending = next(packets, None)
    if not active:
        raise ValueError("No original bag packets for saved scan")
    time, xyz, tag = [np.concatenate(group) for group in zip(*active, strict=True)]
    if np.any(np.diff(time)<0):
        order = np.argsort(time, kind="stable")
        time, xyz, tag = time[order], xyz[order], tag[order]
    target_time = origin + np.rint((begin-base+records[:, 0])*1e9).astype(np.int64)
    starts = np.searchsorted(time, target_time-tolerance_ns)
    ends = np.searchsorted(time, target_time+tolerance_ns, side="right")
    hits = np.full(len(records), -1, dtype=int)
    count = ends-starts
    for shift in range(count.max(initial=0)):
        selected = np.flatnonzero((count > shift) & (hits < 0))
        dest = starts[selected]+shift
        match = np.equal(xyz[dest], records[selected, 1:4]).all(axis=1)
        hits[selected[match]] = dest[match]
    found = hits >= 0
    tags = np.full(len(records), -1, dtype=np.int16)
    tags[found] = tag[hits[found], 1]
    error_ns = time[hits[found]]-target_time[found]
    return pending, found, tags, error_ns


def closest_camera_indices(endpoint_world, pose, intrinsics):
    width, height, fx, fy, cx, cy = intrinsics
    camera = (endpoint_world - pose[:3]) @ Rotation.from_quat(pose[3:]).as_matrix()
    z = camera[:, 2]
    ids = np.flatnonzero(np.isfinite(camera).all(axis=1) & (z > 1) & (z < 40))
    pix = np.floor(camera[ids, :2] / z[ids, None] * [fx, fy] + [cx, cy]).astype(np.int32)
    inside = (pix >= 0).all(axis=1) & (pix < [width, height]).all(axis=1)
    ids, pix = ids[inside], pix[inside]
    order = np.argsort(z[ids], kind="stable")
    flat = pix[order, 0] + int(width) * pix[order, 1]
    keep = order[np.unique(flat, return_index=True)[1]]
    return ids[keep], pix[keep]


def validate(root, stage, destination, save_train=False):
    started = perf_counter()
    cameras = root / "datasets/mid360/E038"
    frontend = root / "FAST-LIVO2/runs"
    old_scans = frontend / "E060/pcd"
    ref = np.loadtxt(frontend / "mid360-qvaD37Ef/imu.tum")
    replay = np.loadtxt(stage / "Log/pcd/lidar_poses.txt")
    poses = {f"{row[0]:.6f}": row for row in replay}
    names = (cameras / "frames.txt").read_text().splitlines()
    test = set((cameras / "test.txt").read_text().splitlines())
    intrinsics = tuple(map(float, (cameras / "intrinsics.txt").read_text().split()))
    if len(ref) != len(names):
        raise ValueError("Reference timestamps and image list differ")
    expected = {f"{r[0]:.6f}": (r, n) for r,n in zip(ref,names,strict=True)}
    errors, range_errors, coordinates, offset, old_coordinates = [], [], [], [], []
    observed_tags, rows = {}, []
    exports = sorted((stage / "ray").glob("*.rays"))
    missing = set(expected) - {p.stem for p in exports}
    if missing:
        raise ValueError(f"Replay is missing {len(missing)} reference scans, starting with {min(missing)}")
    paths = [p for p in exports if p.stem in expected]
    generator = raw_packets(root / "datasets/mid360/mid360-outdoor-1.bag")
    pending = next(generator, None)
    active = deque()
    destination.mkdir(parents=True)
    for i, path in enumerate(paths):
        reference, name = expected[path.stem]
        begin, end, points = read_rays(path)
        if abs(end-reference[0]) > 1e-6:
            raise ValueError("Scan-end timestamp differs from frozen reference")
        valid = np.isfinite(points).all(axis=1)
        pending, matched, tag, timing = verify_raw(generator, pending, active, begin, end, points, 800)
        saved = body_points(stage / "Log/pcd" / (path.stem + ".pcd"))
        if len(saved) != len(points):
            raise ValueError("Saved PCD and native ray rows have different lengths")
        delta = np.linalg.norm(saved[valid]-points[valid,4:7], axis=1)
        if delta.max(initial=0) > 2e-5:
            raise ValueError("Native endpoints do not match replay PCD")
        original = body_points(old_scans / (path.stem + ".pcd"))
        if len(original) == len(points):
            old_coordinates.append(np.linalg.norm(original-saved, axis=1))
        rotation = Rotation.from_quat(reference[4:])
        endpoints = rotation.apply(saved) + reference[1:4]
        ranges = np.linalg.norm(points[:,4:7]-points[:,7:10],axis=1)
        range_error = np.abs(ranges-np.linalg.norm(points[:,1:4],axis=1))
        bad_range = valid & matched & (range_error > 2e-5)
        # The backward loop can revisit its begin() point in earlier IMU intervals.
        # Drop that point even when its range happens to remain within tolerance.
        if np.any(bad_range[1:]):
            raise ValueError(f"Range mismatch outside the first point in {path}")
        chosen = valid & matched & ~bad_range
        range_errors.append(range_error[chosen])
        chosen[0] = False
        errors.append(np.abs(timing))
        coordinates.append(delta)
        offset.append(np.linalg.norm(reference[1:4]-poses[path.stem][1:4]))
        for value, count in zip(*np.unique(tag[chosen], return_counts=True), strict=True):
            observed_tags[int(value)] = observed_tags.get(int(value), 0)+int(count)
        projected = 0
        if name in test or save_train:
            with (cameras / "fast" / (name + ".bin")).open("rb") as stream:
                timestamp, *pose, _ = HEADER.unpack(stream.read(HEADER.size))
            if abs(timestamp-reference[0]) >= 1e-6:
                raise ValueError("Optical and native timestamps differ")
            ids, pixels = closest_camera_indices(endpoints, pose, intrinsics)
            selected = chosen[ids]
            ids,pixels = ids[selected],pixels[selected]
            origins = rotation.apply(points[ids,7:10]) + reference[1:4]
            np.savez_compressed(destination / (name + ".npz"), uv=pixels, index=ids, origin=origins,
                                endpoint=endpoints[ids], tag=tag[ids], time=begin+points[ids,0])
            projected = len(ids)
        rows.append(dict(frame=name, scan_points=len(points), deskewed=int(valid.sum()),
                         verified=int(chosen.sum()), rejected_range=int(bad_range.sum()),
                         rejected_range_max_m=float(range_error[bad_range].max(initial=0)),
                         raw_matched=int(matched.sum()), projected=projected))
        if (i+1)%200 == 0:
            print(f"Verified {i+1}/{len(paths)} scans",flush=True)
    # Ensure the Reader context is finalized even when the replay starts late or ends early.
    generator.close()
    def percentiles(values):
        return np.percentile(np.concatenate(values), [50,95,99,100]).tolist()
    result = dict(scans=len(rows), extra_saved_scans=len(exports)-len(rows), tags=observed_tags,
                  total_points=sum(r["scan_points"] for r in rows), deskewed=sum(r["deskewed"] for r in rows),
                  verified_rays=sum(r["verified"] for r in rows), raw_matched=sum(r["raw_matched"] for r in rows),
                  rejected_range=sum(r["rejected_range"] for r in rows),
                  rejected_range_max_m=max(r["rejected_range_max_m"] for r in rows),
                  excluded_first_rows=len(rows),
                  held_out_projected=sum(r["projected"] for r in rows if r["frame"] in test),
                  train_projected=sum(r["projected"] for r in rows if r["frame"] not in test),
                  order_equal_counts_scans=len(old_coordinates),
                  time_abs_ns=percentiles(errors), range_abs_m=percentiles(range_errors),
                  pcd_endpoint_diff_m=percentiles(coordinates), e060_point_diff_m=percentiles(old_coordinates),
                  replay_center_diff_m=np.percentile(offset,[50,95,99,100]).tolist(),
                  rows=rows, wall_s=perf_counter()-started)
    (destination / "summary.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "run", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--save-train", action="store_true")
    args = parser.parse_args()
    validate(args.root, args.run, args.output, args.save_train)
