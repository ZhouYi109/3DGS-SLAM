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
        if stream.readline().strip() != b"ply" or stream.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError("Expected a binary little-endian Gaussian PLY")
        sections = {}
        for line in stream:
            tokens = line.decode("ascii").split()
            if tokens[0] == "end_header":
                break
            if tokens[0] == "element":
                fields = []
                sections[tokens[1]] = (int(tokens[2]), fields)
            elif tokens[0] == "property":
                fields.append((tokens[2], {"float": "<f4", "char": "i1"}[tokens[1]]))
        else:
            raise ValueError("PLY header is missing end_header")
        if list(sections) not in (["vertex"], ["vertex", "f_rest_exponent"]):
            raise ValueError("Expected Gaussian vertices and optional InstantGS SH exponents")
        count, fields = sections["vertex"]
        layout = np.dtype(fields)
        vertices = np.frombuffer(stream.read(count * layout.itemsize), dtype=layout, count=count)
        properties = list(layout.names)
        packed = np.column_stack([vertices[name] for name in properties])
        if "f_rest_exponent" in sections:
            blocks, exponent_fields = sections["f_rest_exponent"]
            sh_fields = [(name, "i1") for name in properties if layout[name] == "i1"]
            if blocks != (count + 31) // 32 or not sh_fields or sh_fields != exponent_fields:
                raise ValueError("Unexpected InstantGS exponent layout")
            exponents = np.frombuffer(stream.read(), dtype="i1").reshape(blocks, len(sh_fields))
            columns = [properties.index(name) for name, _ in sh_fields]
            # The official loader decodes each coefficient as int8 * 2**exponent,
            # with one exponent per column for every 32 consecutive vertices.
            packed[:, columns] = np.ldexp(packed[:, columns], exponents[np.arange(count) // 32])
        elif stream.read(1):
            raise ValueError("Unexpected trailing data in Gaussian PLY")
    header = [b"ply\n", b"format binary_little_endian 1.0\n", f"element vertex {count}\n".encode()]
    header.extend(f"property float {name}\n".encode() for name in properties)
    header.append(b"end_header\n")
    return header, properties, packed.astype("<f4", copy=False)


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


def footprint_inside(cloud, properties, rotation, translation, intrinsics, size, polygon):
    """Check whether a splat projects mostly inside the selected instance."""
    pose = cloud[:, :3] @ rotation.T + translation
    x, y, z = pose.T
    fx, fy, cx, cy = intrinsics
    centers = np.column_stack((fx * x / z + cx, fy * y / z + cy))
    jacobian = np.zeros((len(cloud), 2, 3))
    jacobian[:, 0, 0], jacobian[:, 1, 1] = fx / z, fy / z
    jacobian[:, 0, 2], jacobian[:, 1, 2] = -fx * x / z**2, -fy * y / z**2
    quat = cloud[:, [properties.index(f"rot_{i}") for i in range(4)]]
    w, a, b, c = (quat / np.linalg.norm(quat, axis=1, keepdims=True)).T
    axes = np.stack((
        1 - 2 * (b*b + c*c), 2 * (a*b - w*c), 2 * (a*c + w*b),
        2 * (a*b + w*c), 1 - 2 * (a*a + c*c), 2 * (b*c - w*a),
        2 * (a*c - w*b), 2 * (b*c + w*a), 1 - 2 * (a*a + b*b),
    ), axis=1).reshape(-1, 3, 3)
    scale = np.exp(cloud[:, [properties.index(f"scale_{i}") for i in range(3)]])
    linear = jacobian @ rotation @ (axes * scale[:, None, :])
    covariance = linear @ linear.transpose(0, 2, 1) + .3 * np.eye(2)
    ellipse = np.linalg.cholesky(covariance)

    angle = np.linspace(0, 2*np.pi, 24, endpoint=False)
    circle = np.stack((np.cos(angle), np.sin(angle)))
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    mask = np.asarray(mask.filter(ImageFilter.MaxFilter(5)))
    support = np.zeros(len(cloud))
    # Annular masses approximate the splat's image-plane Gaussian support
    # at normalized radii 0.8, 1.6, and 2.4 standard deviations.
    for radius, mass in ((.8, .513), (1.6, .351), (2.4, .136)):
        samples = np.rint(centers[:, :, None] + radius * (ellipse @ circle)).astype(int)
        rows, cols = samples[:, 1].clip(0, size[1] - 1), samples[:, 0].clip(0, size[0] - 1)
        support += (mask[rows, cols] > 0).mean(axis=1) * mass
    return support >= .75


def review_thumbnail(image_path, output, polygon, projection, source, accepted):
    with Image.open(image_path) as image:
        panel = image.convert("RGB")
    x, y, _, visible, _ = projection
    draw = ImageDraw.Draw(panel)
    draw.line(polygon + polygon[:1], width=2, fill="#ffffff")
    for indices, color in ((source & ~accepted, "#ff5733"), (accepted, "#28e5c3")):
        draw.point(list(zip(x[visible & indices], y[visible & indices], strict=True)), fill=color)
    panel.save(output)


def main(source, labels, poses, segmentation, review_images, output, backend, method, check_footprint):
    header, properties, cloud = read_cloud(source)
    membership = np.load(labels)
    if membership.shape != (len(cloud),) or not np.isin(membership, [0, 1]).all():
        raise ValueError("Semantic membership must be binary and aligned to PLY rows")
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

    centers_inside = int(accepted.sum())
    if check_footprint:
        for frame, polygon in INSPECTION.items():
            idx = ids[frame]
            accepted[accepted] = footprint_inside(
                cloud[accepted], properties, cameras["rotation"][idx], cameras["translation"][idx],
                intrinsics, size, polygon,
            )

    output.mkdir(parents=True, exist_ok=True)
    if not accepted.any() or np.any(accepted & ~original):
        raise ValueError("Invalid mobile selection")
    object_cloud = cloud[accepted]
    pivot = np.median(object_cloud[:, :3], axis=0)
    object_cloud[:, :3] -= pivot
    # Rejected semantic candidates remain in the background at their original positions.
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
        image = (segmentation / f"{frame}-capture.png" if frame in INSPECTION
                 else review_images / f"{frame}.png")
        review_thumbnail(image, output / f"{frame}-check.png", polygon, projection,
                         original, accepted)

    info = dict(backend=backend, method=method, source=int(len(cloud)), candidates=int(original.sum()),
                centers_inside=centers_inside, footprint_check=check_footprint, laptop=int(accepted.sum()),
                background=int((~accepted).sum()), pivot=pivot.tolist(), views=views,
                vertical_fov=float(np.degrees(2 * np.arctan(size[1] / (2 * intrinsics[1])))),
                review=report)
    (output / "scene.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("source", "labels", "poses", "segmentation", "review_images", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--backend", choices=("FastGS", "InstantGS"), default="FastGS")
    parser.add_argument("--method", choices=("SAGA", "LangSplat"), default="SAGA")
    parser.add_argument("--check-footprint", action="store_true")
    main(**vars(parser.parse_args()))
