"""Per-scan point counts and local isolation diagnostics for MID360."""
import argparse
import csv
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree


def counts(xyz):
    finite = np.isfinite(xyz).all(axis=1)
    zero = (xyz == 0).all(axis=1)
    p = xyz[finite & ~zero]
    if len(p) < 9:
        raise ValueError("Too few valid returns")
    dist, idx = cKDTree(p).query(p, k=9, workers=2)
    spacing = dist[:, 1:].mean(axis=1)
    local = np.median(spacing[idx[:, 1:]], axis=1)
    return dict(records=len(xyz), zero=int(zero.sum()), nonfinite=int((~finite).sum()),
                valid=len(p), isolated=int((spacing > 3 * local).sum()),
                isolated_2x=int((spacing > 2 * local).sum()), isolated_4x=int((spacing > 4 * local).sum()))


def bag_scans(bag):
    from rosbags.rosbag1 import Reader
    dtype = np.dtype([("dt", "<u4"), ("xyz", "<f4", 3), ("attr", "u1", 3)])
    with Reader(bag) as reader:
        lidar = [c for c in reader.connections if c.topic == "/livox/lidar"]
        for i, (_, _, raw) in enumerate(reader.messages(connections=lidar)):
            offset = 16 + struct.unpack_from("<I", raw, 12)[0]
            stamp, size = struct.unpack_from("<QI", raw, offset)
            points = np.frombuffer(raw, dtype=dtype, offset=offset + 20)
            if len(points) != size:
                raise ValueError("MID360 packet length mismatch")
            yield dict(frame=i, timestamp_ns=stamp, **counts(points["xyz"]))


def deskewed_scans(directory, manifest):
    with manifest.open() as handle:
        for info in csv.DictReader(handle):
            stamp = info["timestamp"]
            path = directory / f"{float(stamp):.6f}.pcd"
            header, data = path.read_bytes().split(b"DATA binary\n", 1)
            points = np.frombuffer(data, "<f4").reshape(-1, 8)
            if b"FIELDS x y z intensity" not in header or len(points) != int(info["raw_points"]):
                raise ValueError(f"Unexpected scan {path}")
            yield dict(frame=int(Path(info["frame"]).stem), timestamp_s=stamp,
                       camera_rays=int(info["camera_rays"]), **counts(points[:, :3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--manifest", type=Path, help="E291 scans.csv for a deskewed PCD directory")
    args = parser.parse_args()
    scans = deskewed_scans(args.source, args.manifest) if args.manifest else bag_scans(args.source)
    for i, row in enumerate(scans):
        if not i:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
