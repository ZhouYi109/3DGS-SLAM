"""Fuse registered training Kinect measurements into a common desk point cloud."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


def main(data, output):
    protocol = json.loads((data / "protocol.json").read_text())
    train = set((data / "train.txt").read_text().splitlines())
    test = (data / "test.txt").read_text().splitlines()
    cameras = {camera.name: camera for camera in
               read_extrinsics_binary(str(data / "sparse/0/images.bin")).values()}
    intr, = read_intrinsics_binary(str(data / "sparse/0/cameras.bin")).values()
    fx, fy, cx, cy = intr.params
    names = sorted(path.name for path in (data / "replay_train_depth").glob("*.png"))
    if len(names) != 84 or len(test) != 72 or set(test) & train or not set(names) <= train:
        raise ValueError("Expected the E228 depth subset and original E226 split")
    coords, colors, origins, source_ids = [], [], [], []
    for i, name in enumerate(names):
        camera = cameras[name]
        rotation = qvec2rotmat(camera.qvec)
        origins.append(-rotation.T @ camera.tvec)
        with Image.open(data / "replay_train_depth" / name) as image:
            z = np.asarray(image, dtype=np.float32)[::3, ::3] / protocol["depth_scale"]
        near, far = protocol["depth_range"]
        y, x = np.where((z >= near) & (z <= far))
        depth = z[y, x]
        local = np.column_stack(((x*3-cx)*depth/fx, (y*3-cy)*depth/fy, depth))
        coords.append(((local-camera.tvec) @ rotation).astype("float32"))
        with Image.open(data / "images" / name) as image:
            colors.append(np.asarray(image.convert("RGB"))[y*3, x*3])
        source_ids.append(np.full(len(y), i, dtype=np.int16))
    points = np.concatenate(coords)
    rgb = np.concatenate(colors)
    source_ids = np.concatenate(source_ids)
    raw_count = len(points)
    voxel = .012
    grid = np.floor(points / voxel).astype("int32")
    _, first, inverse, counts = np.unique(
        grid, axis=0, return_index=True, return_inverse=True, return_counts=True)
    supported = counts >= 2
    coord = np.column_stack([np.bincount(inverse, weights=column) / counts
                             for column in points.T])[supported].astype("float32")
    color = np.column_stack([np.bincount(inverse, weights=column) / counts
                             for column in rgb.T])[supported].round().astype("uint8")
    centers = np.asarray(origins)[source_ids[first[supported]]]
    tree = cKDTree(coord)
    normal = np.empty_like(coord)
    for start in range(0, len(coord), 10000):
        stop = min(start + 10000, len(coord))
        _, ids = tree.query(coord[start:stop], k=20, workers=4)
        neighborhood = coord[ids]
        neighborhood -= neighborhood.mean(axis=1, keepdims=True)
        _, vectors = np.linalg.eigh(neighborhood.transpose(0, 2, 1) @ neighborhood)
        axes = vectors[:, :, 0]
        towards_camera = ((centers[start:stop] - coord[start:stop]) * axes).sum(axis=1) >= 0
        normal[start:stop] = axes * np.where(towards_camera, 1., -1.)[:, None]
    rotation = np.stack([qvec2rotmat(cameras[name].qvec) for name in test])
    translation = np.stack([cameras[name].tvec for name in test])
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "desk_points.npz", coord=coord, color=color, normal=normal,
                        rotation=rotation, translation=translation, intrinsics=intr.params,
                        size=[intr.width, intr.height], test=test)
    summary = dict(train=names, test=test, sampled_measurements=raw_count, points=len(coord),
                   voxel_m=voxel, bounds=[coord.min(0).tolist(), coord.max(0).tolist()])
    (output / "geometry.json").write_text(json.dumps(summary, indent=2) + "\n")
    print({k: v for k, v in summary.items() if k not in ("train", "test")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
