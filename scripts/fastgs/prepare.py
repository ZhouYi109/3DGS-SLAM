"""Expose E036 images and poses in FastGS format, adding unused normal fields."""
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

source, dest = (Path(p).resolve() for p in sys.argv[1:])
seed = PlyData.read(source / "sparse/0/points3D.ply")["vertex"].data
cloud = np.zeros(len(seed), dtype=seed.dtype.descr + [(n, "<f4") for n in ("nx", "ny", "nz")])
for field in seed.dtype.names:
    cloud[field] = seed[field]
sparse = dest / "sparse/0"
sparse.mkdir(parents=True)
(dest / "images").symlink_to(source / "images", target_is_directory=True)
for name in ("cameras.bin", "images.bin"):
    (sparse / name).symlink_to(source / "sparse/0" / name)
PlyData([PlyElement.describe(cloud, "vertex")]).write(sparse / "points3D.ply")
print(f"{len(cloud)} LiDAR points", flush=True)
