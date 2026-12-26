"""Build the E038 split in the FAST-LIVO2 world for offline 3DGS."""
import struct
import sys
from pathlib import Path

import numpy as np

source, dest = (Path(x).resolve() for x in sys.argv[1:])
frames = (source / "frames.txt").read_text().splitlines()
train = (source / "train.txt").read_text().splitlines()
test = (source / "test.txt").read_text().splitlines()
assert train == [name for i, name in enumerate(frames) if i % 8]
assert test == frames[::8]

parts = []
for name in train:
    with (source / "fast" / f"{name}.bin").open("rb") as stream:
        stream.seek(64)
        count, = struct.unpack("<i", stream.read(4))
        samples = np.fromfile(stream, dtype="<f4").reshape(-1, 9)
    assert len(samples) == count
    parts.append(samples[:, :6].copy())
points = np.vstack(parts)
points = points[np.unique(np.floor(points[:, :3] / 0.05), axis=0, return_index=True)[1]]
sparse = dest / "sparse/0"
sparse.mkdir(parents=True)
for name in ("images", "frames.txt", "train.txt", "test.txt"):
    (dest / name).symlink_to(source / name, target_is_directory=name == "images")
for alias, name in (("cameras.bin", "cameras.bin"), ("images.bin", "images_fast.bin")):
    (sparse / alias).symlink_to(source / "sparse/0" / name)
vertices = np.empty(len(points), dtype=[("xyz", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)])
vertices["xyz"], vertices["normal"], vertices["rgb"] = points[:, :3], 0, points[:, 3:]
with (sparse / "points3D.ply").open("wb") as stream:
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header += [f"property float {n}" for n in ("x", "y", "z", "nx", "ny", "nz")]
    header += [f"property uchar {n}" for n in ("red", "green", "blue")]
    stream.write(("\n".join(header + ["end_header", ""])).encode())
    vertices.tofile(stream)
print(f"{len(train)} train frames, {len(test)} test frames, {len(points)} seed points")
