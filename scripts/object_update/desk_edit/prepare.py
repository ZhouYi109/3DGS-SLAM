"""Split an audited TUM Desk laptop from its source 3DGS PLY."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# Traced from original RGB in the two E318 displayed views. The other
# two silhouettes are used only to review the resulting selection.
INSPECTION = {
    "000144": [(44, 259), (129, 244), (157, 170), (168, 174), (199, 221),
               (164, 306), (153, 318), (54, 337)],
    "000184": [(145, 111), (215, 105), (267, 96), (283, 224),
               (277, 240), (228, 316), (107, 294), (100, 283), (166, 220)],
}
CHECK = {
    "000152": [(146, 205), (231, 203), (266, 137), (279, 141),
               (307, 179), (260, 273), (146, 288)],
    "000192": [(112, 148), (258, 139), (273, 251), (284, 279),
               (237, 364), (74, 352), (70, 343), (137, 266)],
}


def read_cloud(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        header = []
        for line in stream:
            header.append(line)
            if line.strip() == b"end_header":
                break
        if header[1].strip() != b"format binary_little_endian 1.0":
            raise ValueError("Expected a binary little-endian FastGS PLY")
        count, = [int(line.split()[2]) for line in header if line.startswith(b"element vertex ")]
        properties = [line.split()[2].decode() for line in header if line.startswith(b"property float ")]
        packed = np.frombuffer(stream.read(), dtype="<f4").reshape(count, len(properties))
    return header, properties, packed


def write_cloud(path, header, packed):
    with gzip.open(path, "wb", compresslevel=4) as stream:
        for line in header:
            stream.write(f"element vertex {len(packed)}\n".encode()
                         if line.startswith(b"element vertex ") else line)
        stream.write(packed.tobytes())


def project(xyz, rotation, translation, intrinsics, size, polygon):
    local = xyz @ rotation.T + translation
    z = local[:, 2]
    fx, fy, cx, cy = intrinsics
    x = np.rint(local[:, 0] / z * fx + cx).astype(int)
    y = np.rint(local[:, 1] / z * fy + cy).astype(int)
    w, h = size
    visible = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    raster = Image.new("L", size)
    ImageDraw.Draw(raster).polygon(polygon, fill=255)
    # A two-pixel margin accommodates registration and manual contour precision.
    mask = np.asarray(raster.filter(ImageFilter.MaxFilter(5)))
    hit = np.zeros(len(x), dtype=bool)
    hit[visible] = mask[y[visible], x[visible]] != 0
    return x, y, z, visible, hit


def review_thumbnail(image_path, output, polygon, projection, source, accepted):
    with Image.open(image_path) as image:
        panel = image.convert("RGB")
    x, y, _, visible, _ = projection
    draw = ImageDraw.Draw(panel)
    draw.line(polygon + polygon[:1], width=2, fill="#ffffff")
    for indices, color in ((source & ~accepted, "#ff5733"), (accepted, "#28e5c3")):
        draw.point(list(zip(x[visible & indices], y[visible & indices], strict=True)), fill=color)
    panel.save(output)


def main(source, labels, poses, e318, review_images, output):
    header, properties, cloud = read_cloud(source)
    membership = np.load(labels)
    if membership.shape != (len(cloud),) or not np.isin(membership, [0, 1]).all():
        raise ValueError("E318 membership must be binary and aligned to PLY rows")
    original = membership.astype(bool)
    if properties[:3] != ["x", "y", "z"]:
        raise ValueError("Unexpected Gaussian coordinate order")
    xyz = cloud[:, :3]
    cameras = np.load(poses)
    ids = {Path(frame).stem: i for i, frame in enumerate(cameras["test"])}
    intrinsics = cameras["intrinsics"]
    size = tuple(int(n) for n in cameras["size"])
    accepted = original.copy()
    projections, views = {}, {}
    for frame, polygon in (INSPECTION | CHECK).items():
        idx = ids[frame]
        rotation, translation = cameras["rotation"][idx], cameras["translation"][idx]
        projections[frame] = project(xyz, rotation, translation, intrinsics, size, polygon)
        views[frame] = dict(position=(-rotation.T @ translation).tolist(),
                            forward=rotation[2].tolist(), up=(-rotation[1]).tolist())
        if frame in INSPECTION:
            accepted &= projections[frame][-1]

    output.mkdir(parents=True, exist_ok=True)
    if not accepted.any() or np.any(accepted & ~original):
        raise ValueError("Invalid mobile selection")
    object_cloud = cloud[accepted]
    pivot = np.median(object_cloud[:, :3], axis=0)
    object_cloud[:, :3] -= pivot
    # All rejected E318 labels remain in the background at their original positions.
    write_cloud(output / "background.ply.gz", header, cloud[~accepted])
    write_cloud(output / "laptop.ply.gz", header, object_cloud)
    np.save(output / "mobile_ids.npy", np.flatnonzero(accepted))
    report = {}
    for frame, polygon in (INSPECTION | CHECK).items():
        projection = projections[frame]
        outside = projection[-2] & ~projection[-1]
        report[frame] = dict(use="selection" if frame in INSPECTION else "review",
                             original_outside=int((outside & original).sum()),
                             accepted_outside=int((outside & accepted).sum()))
        image = (e318 / f"{frame}-capture.png" if frame in INSPECTION
                 else review_images / f"{frame}.png")
        review_thumbnail(image, output / f"{frame}-check.png", polygon, projection,
                         original, accepted)

    info = dict(source=int(len(cloud)), saga=int(original.sum()), laptop=int(accepted.sum()),
                background=int((~accepted).sum()), pivot=pivot.tolist(), views=views,
                vertical_fov=float(np.degrees(2 * np.arctan(size[1] / (2 * intrinsics[1])))),
                review=report)
    (output / "scene.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("source", "labels", "poses", "e318", "review_images", "output"):
        parser.add_argument(argument, type=Path)
    main(**vars(parser.parse_args()))
