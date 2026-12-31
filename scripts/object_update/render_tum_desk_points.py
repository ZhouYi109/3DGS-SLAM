"""Render frozen 3D predictions in the two shared TUM Desk cameras."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


FRAMES = ("000144.png", "000184.png")
METHODS = ("ptv3", "pointnet2", "randla")
PALETTE = {
    "wall": (126, 178, 224), "floor": (195, 154, 113), "ceiling": (221, 222, 174),
    "table": (89, 177, 121), "chair": (155, 117, 224), "window": (94, 193, 193),
    "door": (200, 144, 87), "storage": (230, 155, 208), "sofa": (217, 128, 118),
    "board": (173, 154, 98), "other": (140, 149, 158),
}
ALIASES = {"desk": "table", "cabinet": "storage", "bookshelf": "storage", "bookcase": "storage"}


def projection(coord, rotation, translation, intrinsics, size):
    width, height = size
    fx, fy, cx, cy = intrinsics
    camera = coord @ rotation.T + translation
    ids = np.flatnonzero(camera[:, 2] > .2)
    x, y, z = camera[ids].T
    u = np.rint(fx*x/z + cx).astype(int)
    v = np.rint(fy*y/z + cy).astype(int)
    output = np.full(width * height, -1, dtype=np.int32)
    nearest = np.full(width * height, np.inf)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            radius2 = dx*dx+dy*dy
            if radius2 > 9:
                continue
            px, py = u+dx, v+dy
            valid = (px >= 0) & (py >= 0) & (px < width) & (py < height)
            pixel = px[valid] + width * py[valid]
            distance = z[valid] + radius2 * .005
            order = np.lexsort((distance, pixel))
            unique = np.r_[True, pixel[order][1:] != pixel[order][:-1]]
            wins = order[unique] if len(order) else order
            use = wins[distance[wins] < nearest[pixel[wins]]]
            output[pixel[use]] = ids[valid][use]
            nearest[pixel[use]] = distance[use]
    return output.reshape(height, width)


def save(path, index, values):
    pixels = np.full(index.shape + (3,), 244, dtype=np.uint8)
    valid = index >= 0
    pixels[valid] = values[index[valid]]
    Image.fromarray(pixels).save(path)


def main(run):
    with np.load(run / "desk_points.npz") as stored:
        data = {key: stored[key] for key in stored.files}
    results = {}
    for method in METHODS:
        labels = np.load(run / method / "label.npy")
        summary = json.loads((run / method / "summary.json").read_text())
        names = summary["classes"]
        categories = [ALIASES.get(name, name) for name in names]
        colors = np.array([PALETTE.get(name, PALETTE["other"]) for name in categories], dtype=np.uint8)
        results[method] = (labels, names, colors[labels])
    views = {}
    for frame in FRAMES:
        i, = np.flatnonzero(data["test"] == frame)
        index = projection(data["coord"], data["rotation"][i], data["translation"][i],
                           data["intrinsics"], data["size"])
        valid = index >= 0
        prefix = Path(frame).stem
        save(run / f"{prefix}-points.png", index, data["color"])
        counts = {}
        for method, (labels, names, colors) in results.items():
            save(run / f"{prefix}-{method}.png", index, colors)
            count = np.bincount(labels[index[valid]], minlength=len(names))
            counts[method] = dict(zip(names, count.tolist(), strict=True))
        views[frame] = dict(coverage=float(valid.mean()), pixel_counts=counts)
    (run / "views.json").write_text(json.dumps(views, indent=2) + "\n")
    print(json.dumps(views))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(**vars(parser.parse_args()))
