"""Expose the E039 model and LiDAR seed in NeRFICG's COLMAP format."""
import struct
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData
import pycolmap

source, dest = (Path(arg).resolve() for arg in sys.argv[1:])
sparse = dest / "sparse/0"
sparse.mkdir(parents=True, exist_ok=True)
for name in ("images", "train.txt", "test.txt"):
    link = dest / name
    if not link.exists():
        link.symlink_to(source / name, target_is_directory=name == "images")
for name in ("cameras.bin", "images.bin"):
    link = sparse / name
    if not link.exists():
        link.symlink_to(source / "sparse/0" / name)
seed = PlyData.read(source / "sparse/0/points3D.ply")["vertex"].data
points = np.zeros(len(seed), dtype=[
    ("id", "<u8"), ("xyz", "<f8", (3,)), ("color", "u1", (3,)),
    ("error", "<f8"), ("track_size", "<u8"),
])
points["id"] = np.arange(1, len(seed) + 1)
points["xyz"] = np.column_stack([seed[key] for key in ("x", "y", "z")])
points["color"] = np.column_stack([seed[key] for key in ("red", "green", "blue")])
with (sparse / "points3D.bin").open("wb") as stream:
    stream.write(struct.pack("<Q", len(points)))
    points.tofile(stream)
model = pycolmap.Reconstruction(sparse)
names = sorted(image.name for image in model.images.values())
train = (dest / "train.txt").read_text().splitlines()
test = (dest / "test.txt").read_text().splitlines()
assert test == names[::8] and train == [name for i, name in enumerate(names) if i % 8]
assert len(model.points3D) == len(points)
print(f"{len(train)} training frames, {len(test)} test frames, {len(points)} seed points")
