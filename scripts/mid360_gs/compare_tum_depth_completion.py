"""Benchmark depth completion using identical reprojected E226 training samples."""

import argparse
import csv
import json
import struct
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def frames(data, split):
    return (data / f"{split}.txt").read_text().splitlines()


def save_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def prepare(data, output):
    from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary

    start = perf_counter()
    train, test = frames(data, "train"), frames(data, "test")
    if len(set(train)) != 499 or len(set(test)) != 72 or set(train) & set(test):
        raise ValueError("Expected the frozen 499/72 E226 split")
    camera, = read_intrinsics_binary(str(data / "sparse/0/cameras.bin")).values()
    views = read_extrinsics_binary(str(data / "sparse/0/images.bin"))
    world_to_camera = {}
    for view in views.values():
        transform = np.eye(4)
        transform[:3, :3] = qvec2rotmat(view.qvec)
        transform[:3, 3] = view.tvec
        world_to_camera[view.name] = transform
    fx, fy, cx, cy = camera.params
    # Reflect E226's pixel-edge convention in projection and OpenCV's pixel centers in inference.
    intrinsics = [[fx, 0, cx - .5], [0, fy, cy - .5], [0, 0, 1]]
    width, height = camera.width, camera.height
    near, far = json.loads((data / "protocol.json").read_text())["depth_range"]
    capture_times = {}
    with (data / "manifest.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            capture_times[row["frame"]] = float(row["rgb_time"])
    points = {}
    for name in train:
        with (data / "training_packets" / f"{name}.bin").open("rb") as stream:
            *_, count = struct.unpack("<8di", stream.read(68))
            points[name] = np.frombuffer(stream.read(), dtype="<f4").reshape(count, 9)[:, :3]
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    used = set()
    nearest_test = {
        name: min(test, key=lambda target: abs(capture_times[name] - capture_times[target]))
        for name in train
    }
    for target in test:
        ordered = sorted(train, key=lambda name: abs(capture_times[name] - capture_times[target]))
        sources = [name for i, name in enumerate(ordered) if i < 8 or nearest_test[name] == target]
        used.update(sources)
        world = np.concatenate([points[name] for name in sources])
        pose = world_to_camera[target]
        x, y, z = (world @ pose[:3, :3].T + pose[:3, 3]).T
        valid = (near <= z) & (z <= far)
        x, y, z = x[valid], y[valid], z[valid]
        u = np.floor(fx * x / z + cx).astype(np.intp)
        v = np.floor(fy * y / z + cy).astype(np.intp)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        depth = np.full((height, width), np.inf, dtype=np.float32)
        np.minimum.at(depth, (v[inside], u[inside]), z[inside])
        depth[~np.isfinite(depth)] = 0
        np.save(output / f"{target}.npy", depth)
        rows.append(dict(frame=target, sources=sources, points=len(world),
                         projected_points=int(inside.sum()), anchors=int(np.count_nonzero(depth))))
    if used != set(train):
        raise ValueError("The projection windows did not use every training frame")
    poses = {name: np.linalg.inv(pose).tolist() for name, pose in world_to_camera.items()}
    save_json(output / "inputs.json", dict(
        train=len(train), test=len(test), unique_points=sum(map(len, points.values())),
        window_points=sum(row["points"] for row in rows),
        projected_points=sum(row["projected_points"] for row in rows),
        anchors=sum(row["anchors"] for row in rows),
        intrinsics=intrinsics, poses=poses, frames=rows, wall_s=perf_counter() - start,
    ))


def projection(depth):
    distance, indices = distance_transform_edt(depth == 0, return_indices=True)
    return np.where(distance <= 2.0, depth[tuple(indices)], 0)


def prepare_context(data, inputs, output):
    """Project each frozen query's training point pool into its three RGB context views."""
    start = perf_counter()
    info = json.loads((inputs / "inputs.json").read_text())
    train = set(frames(data, "train"))
    near, far = json.loads((data / "protocol.json").read_text())["depth_range"]
    k = np.asarray(info["intrinsics"])
    # Match prepare(): floor coordinates in the original pixel-edge convention.
    cx, cy = k[:2, 2] + .5
    world_to_camera = {name: np.linalg.inv(pose) for name, pose in info["poses"].items()}

    @lru_cache(maxsize=32)
    def points(name):
        with (data / "training_packets" / f"{name}.bin").open("rb") as stream:
            *_, count = struct.unpack("<8di", stream.read(68))
            return np.frombuffer(stream.read(), dtype="<f4").reshape(count, 9)[:, :3]

    output.mkdir(parents=True, exist_ok=False)
    records = []
    for row in info["frames"]:
        target, sources = row["frame"], row["sources"]
        context = sources[:3]
        if len(set(context)) != 3 or target in train or not set(sources) <= train:
            raise ValueError(f"Unexpected training point sources for {target}")
        target_depth = np.load(inputs / f"{target}.npy")
        height, width = target_depth.shape
        world = np.concatenate([points(name) for name in sources])
        anchors = []
        for name in context:
            pose = world_to_camera[name]
            x, y, z = (world @ pose[:3, :3].T + pose[:3, 3]).T
            valid = (near <= z) & (z <= far)
            x, y, z = x[valid], y[valid], z[valid]
            u = np.floor(k[0, 0] * x / z + cx).astype(np.intp)
            v = np.floor(k[1, 1] * y / z + cy).astype(np.intp)
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            depth = np.full((height, width), np.inf, dtype=np.float32)
            np.minimum.at(depth, (v[inside], u[inside]), z[inside])
            depth[~np.isfinite(depth)] = 0
            if not np.any(depth):
                raise ValueError(f"No depth prompts in {target}'s context view {name}")
            anchors.append(depth)
        np.save(output / f"{target}.npy", np.stack(anchors))
        records.append(dict(frame=target, context=context, source_points=len(world),
                            target_anchors=int(np.count_nonzero(target_depth)),
                            context_anchors=[int(np.count_nonzero(depth)) for depth in anchors]))
    save_json(output / "context.json", dict(frames=records, wall_s=perf_counter() - start))


def predictors(method, weights, spnet_source, dinov2_source, input_info, data, context_inputs=None):
    if method == "projection":
        return lambda depth, row: projection(depth)

    import torch

    @lru_cache(maxsize=16)
    def rgb(name):
        with Image.open(data / "images" / name) as image:
            return np.asarray(image.convert("RGB")).copy()

    if method == "spnet":
        sys.path.insert(0, str(spnet_source))
        from SPNet.src.networks import V2Net

        model = V2Net([192, 384, 768, 1536], [3, 3, 27, 3], .2, "CNX")
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["network"])
        model.cuda().eval()

        @torch.inference_mode()
        def predict_view(depth, name):
            image = torch.from_numpy(rgb(name)).to("cuda").permute(2, 0, 1)[None] / 255.
            anchors = torch.from_numpy(depth).to("cuda")[None, None] / 200.
            return (model(image, anchors, (anchors > 0).float())[0, 0] * 200.).float().cpu().numpy()

        def predict(depth, row):
            target = predict_view(depth, row["frame"])
            if context_inputs is None:
                return target
            context_depths = np.load(context_inputs / f"{row['frame']}.npy")
            if context_depths.shape != (3, *depth.shape):
                raise ValueError(f"Unexpected context depth shape for {row['frame']}")
            context = [predict_view(prompt, name)
                       for prompt, name in zip(context_depths, row["sources"][:3])]
            return np.stack([target, *context])

        return predict

    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    hub_load = torch.hub.load

    def load_local_dinov2(repo, model_name, **kwargs):
        if repo != "facebookresearch/dinov2":
            raise ValueError(f"Unexpected Torch Hub dependency: {repo}")
        return hub_load(str(dinov2_source), model_name, source="local", **kwargs)

    with patch.object(torch.hub, "load", load_local_dinov2):
        model = MapAnything.from_pretrained(str(weights), local_files_only=True, strict=True).cuda().eval()
    intrinsics = np.asarray(input_info["intrinsics"], dtype=np.float32)
    intrinsics[:2, 2] += [2, 5]

    def view(name):
        image = np.pad(rgb(name), ((5, 5), (2, 2), (0, 0)), mode="edge")
        pose = np.asarray(input_info["poses"][name], dtype=np.float32)
        return dict(img=image, intrinsics=intrinsics.copy(), camera_poses=pose,
                    is_metric_scale=torch.tensor([True]))

    @torch.inference_mode()
    def predict(depth, row):
        target = view(row["frame"])
        views = [target, *(view(name) for name in row["sources"][:3])]
        prompts = () if depth is None else (depth,)
        if context_inputs is not None:
            context_depths = np.load(context_inputs / f"{row['frame']}.npy")
            if context_depths.shape != (3, *depth.shape):
                raise ValueError(f"Unexpected context depth shape for {row['frame']}")
            prompts += tuple(context_depths)
        for input_view, prompt in zip(views, prompts):
            input_view["depth_z"] = np.pad(prompt, ((5, 5), (2, 2)))
        inputs = preprocess_inputs(views, resize_mode="fixed_size", size=(644, 490))
        # Padding preserves the exact sparse inputs instead of losing samples during a resize.
        for input_view, prompt in zip(inputs, prompts):
            observed = input_view["depth_z"].squeeze().numpy()[5:-5, 2:-2]
            if not np.array_equal(observed, prompt):
                raise ValueError("MapAnything preprocessing changed the sparse prompts")
        predictions = model.infer(inputs, apply_mask=False)
        if context_inputs is None and depth is not None:
            return predictions[0]["depth_z"][0, 5:-5, 2:-2, 0].float().cpu().numpy()
        if len(predictions) != len(views):
            raise ValueError("Expected one depth prediction per view")
        return np.stack([prediction["depth_z"][0, 5:-5, 2:-2, 0].float().cpu().numpy()
                         for prediction in predictions])

    return predict


def predict(args):
    inputs = json.loads((args.inputs / "inputs.json").read_text())
    rows = inputs["frames"][:args.limit]
    start = perf_counter()
    run = predictors(args.method, args.weights, args.spnet_source, args.dinov2_source, inputs, args.data,
                     args.context_inputs)
    load_s = perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=False)
    without_depth = args.method == "mapanything-no-depth"
    export_context = args.context_inputs is not None or without_depth
    if export_context:
        (args.output / "context").mkdir()
    times = []
    for index, row in enumerate(rows, 1):
        frame = row["frame"]
        if without_depth:
            depth = None
            with Image.open(args.data / "images" / frame) as image:
                shape = (image.height, image.width)
        else:
            depth = np.load(args.inputs / f"{frame}.npy")
            shape = depth.shape
        started = perf_counter()
        prediction = run(depth, row)
        times.append(perf_counter() - started)
        if export_context:
            if prediction.shape != (4, *shape):
                raise ValueError(f"Expected four depth maps for {frame}")
            np.save(args.output / "context" / f"{frame}.npy", prediction[1:])
            prediction = prediction[0]
        if prediction.shape != shape:
            raise ValueError(f"Unexpected prediction shape for {frame}")
        np.save(args.output / f"{frame}.npy", prediction.astype(np.float32, copy=False))
        if index % 12 == 0 or index == len(rows):
            print(f"{args.method} {index}/{len(rows)}", flush=True)
    save_json(args.output / "timing.json", dict(
        frames=len(rows), model_load_s=load_s, inference_s=sum(times), wall_s=perf_counter() - start,
        output_depth_maps=len(rows) * (4 if export_context else 1),
        per_query_s=times,
    ))


def scores(prediction, gt, mask):
    errors = (prediction[mask] - gt[mask]).astype(np.float64)
    return dict(pixels=int(errors.size), abs_m=float(np.abs(errors).sum()),
                sq_m2=float(np.dot(errors, errors)))


def audit(data, inputs, runs, output):
    protocol = json.loads((data / "protocol.json").read_text())
    near, far = protocol["depth_range"]
    methods = {key: Path(path) for key, path in (entry.split("=", 1) for entry in runs)}
    neural = set(methods) - {"projection"}
    rows = []
    for frame in frames(data, "test"):
        with Image.open(data / "test_depth" / frame) as image:
            gt = np.asarray(image, dtype=np.float32) / protocol["depth_scale"]
        valid = (gt >= near) & (gt <= far)
        anchors = np.load(inputs / f"{frame}.npy") > 0
        region = valid & ~anchors
        prediction = {name: np.load(path / f"{frame}.npy") for name, path in methods.items()}
        covered = {name: region & np.isfinite(pred) & (pred > 0) for name, pred in prediction.items()}
        common = np.logical_and.reduce(list(covered.values()))
        neural_common = np.logical_and.reduce([covered[name] for name in sorted(neural)]) if neural else common
        for name, depth in prediction.items():
            row = dict(frame=frame, method=name, valid=int(valid.sum()), holes=int(region.sum()),
                       valid_anchors=int((valid & anchors).sum()))
            masks = {"covered": covered[name], "common": common}
            if name in neural:
                masks["neural_common"] = neural_common
            for kind, mask in masks.items():
                row.update({f"{kind}_{k}": v for k, v in scores(depth, gt, mask).items()})
            rows.append(row)
    summary = {}
    for name, path in methods.items():
        group = [row for row in rows if row["method"] == name]
        sums = {key: sum(row[key] for row in group) for key in group[0] if key not in {"frame", "method"}}
        result = {key: sums[key] for key in ("valid", "holes", "valid_anchors")}
        for kind in ("covered", "common", "neural_common"):
            count = sums.get(f"{kind}_pixels", 0)
            if count:
                result[kind] = dict(pixels=count, coverage=count / sums["holes"],
                                    mae_m=sums[f"{kind}_abs_m"] / count,
                                    rmse_m=(sums[f"{kind}_sq_m2"] / count) ** .5)
        result["timing"] = json.loads((path / "timing.json").read_text())
        summary[name] = result
    output.mkdir(parents=True, exist_ok=False)
    with (output / "per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    save_json(output / "metrics.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "prepare-context", "predict", "audit"):
        sub = commands.add_parser(command)
        sub.add_argument("data", type=Path)
        sub.add_argument("output", type=Path)
        if command != "prepare":
            sub.add_argument("inputs", type=Path)
        if command == "predict":
            sub.add_argument("method", choices=("projection", "spnet", "mapanything", "mapanything-no-depth"))
            sub.add_argument("--weights", type=Path)
            sub.add_argument("--spnet-source", type=Path)
            sub.add_argument("--dinov2-source", type=Path)
            sub.add_argument("--limit", type=int)
            sub.add_argument("--context-inputs", type=Path, help="Prepared sparse prompts for three context views")
        if command == "audit":
            sub.add_argument("runs", nargs="+", metavar="METHOD=DIR")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, args.output)
    elif args.command == "prepare-context":
        prepare_context(args.data, args.inputs, args.output)
    elif args.command == "predict":
        if args.context_inputs is not None and args.method not in ("mapanything", "spnet"):
            parser.error("--context-inputs requires mapanything or spnet with sparse depth")
        predict(args)
    else:
        audit(args.data, args.inputs, args.runs, args.output)


if __name__ == "__main__":
    main()
