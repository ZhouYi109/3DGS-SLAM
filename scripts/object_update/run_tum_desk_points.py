"""Run three pretrained point segmenters on the same TUM Desk cloud."""

import argparse
import ast
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


S3DIS = ("ceiling", "floor", "wall", "beam", "column", "window", "door",
         "table", "chair", "sofa", "bookcase", "board", "clutter")


def pointnet2(coord, color, assets, device, reference=False):
    project = assets / "Pointnet_Pointnet2_pytorch"
    sys.path.insert(0, str(project))
    from models.pointnet2_sem_seg import get_model

    checkpoint = project / "log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth"
    model = get_model(len(S3DIS)).to(device).eval()
    numpy_scalar = np.core.multiarray.scalar
    legacy_scalar = (numpy_scalar, "numpy.core.multiarray.scalar")
    allowed = [legacy_scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    coord = coord - coord.min(axis=0)
    maximum = coord.max(axis=0).clip(min=1e-6)
    points = np.float32(np.column_stack((coord, color / 255., coord / maximum)))
    grid = (np.ceil((maximum[:2] - 1.) / .5).astype(int) + 1).clip(min=1)
    rng = np.random.default_rng(320)
    def blocks():
        for y, x in np.ndindex(grid[1], grid[0]):
            upper = np.minimum(np.array([x, y]) * .5 + 1., maximum[:2])
            lower = upper - 1.
            local = np.flatnonzero(((coord[:, :2] >= lower-.001) &
                                    (coord[:, :2] <= upper+.001)).all(axis=1))
            if len(local):
                missing = -len(local) % 4096
                ids = rng.permutation(np.r_[local, rng.choice(local, missing, replace=missing > len(local))])
                feat = points[ids].copy()
                feat[:, :2] -= lower + .5
                yield from zip(ids.reshape(-1, 4096), feat.reshape(-1, 4096, 9), strict=True)

    scores = np.zeros((len(points), len(S3DIS)), dtype="float32")
    visits = np.zeros(len(points), dtype=np.int32)
    for _ in range(3 if reference else 1):
        batches = list(blocks())
        for start in range(0, len(batches), 8):
            ids, values = zip(*batches[start:start+8], strict=True)
            logits, _ = model(torch.from_numpy(np.stack(values)).to(device).transpose(1, 2))
            ids = np.concatenate(ids)
            if reference:
                np.add.at(scores, (ids, logits.argmax(-1).cpu().numpy().reshape(-1)), 1)
            else:
                np.add.at(scores, ids, logits.exp().cpu().numpy().reshape(-1, len(S3DIS)))
            np.add.at(visits, ids, 1)
    if not visits.all():
        raise ValueError("PointNet++ blocks missed input points")
    return scores.argmax(1), S3DIS


def randla_model(path, device):
    # Keep the published torch network, without Open3D's training scaffold.
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    network = ast.Module(body=[node for node in source.body if isinstance(node, ast.ClassDef)],
                         type_ignores=[])

    class BaseModel(nn.Module):
        def __init__(self, **config):
            super().__init__()
            self.cfg = SimpleNamespace(**config)
            self.rng = np.random.default_rng(320)
            self.device = device

    namespace = dict(torch=torch, nn=nn, np=np, BaseModel=BaseModel,
                     SemsegAugmentation=lambda *args, **kwargs: None)
    exec(compile(network, str(path), "exec"), namespace)
    return namespace["RandLANet"](num_layers=5, num_points=40960, num_classes=13,
                                  ignored_label_inds=[], sub_sampling_ratio=[4, 4, 4, 4, 2],
                                  in_channels=6, dim_output=[16, 64, 128, 256, 512],
                                  grid_size=.04).to(device).eval()


def randla(coord, color, assets, device, reference=False):
    from scipy.spatial import cKDTree

    model = randla_model(assets / "randlanet_upstream.py", device)
    checkpoint = torch.load(assets / "randlanet_s3dis.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    grid = np.floor(coord / .04).astype("int32")
    _, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)

    def average(values):
        return np.float32(np.column_stack([np.bincount(inverse, weights=channel) / counts
                                           for channel in values.T]))

    xyz, rgb = average(coord), average(color)
    tree = cKDTree(xyz)
    rng = np.random.default_rng(320)
    scores = np.zeros((len(xyz), len(S3DIS)), dtype="float32")
    count = min(len(xyz), 40960)
    visits = np.zeros(len(xyz), dtype=np.int32)
    possibility = rng.random(len(xyz)) * 1e-3 if reference else None
    while (possibility.min() <= .5 if reference else visits.min() < 2):
        center = xyz[np.argmin(possibility if reference else visits)]
        _, nearest = tree.query(center, k=count, workers=4)
        chosen = rng.permutation(np.r_[nearest, rng.choice(nearest, 40960-count)])
        points = xyz[chosen].copy()
        points[:, :2] -= points[:, :2].mean(0)
        inputs = dict(features=torch.from_numpy(np.column_stack((points, rgb[chosen])))[None],
                      coords=[], neighbor_indices=[], sub_idx=[], interp_idx=[])
        for ratio in (4, 4, 4, 4, 2):
            _, neighbors = cKDTree(points).query(points, k=16, workers=4)
            sampled = points[:len(points)//ratio]
            _, nearest = cKDTree(sampled).query(points, k=[1], workers=4)
            inputs["coords"].append(torch.from_numpy(points)[None])
            inputs["neighbor_indices"].append(torch.from_numpy(neighbors)[None])
            inputs["sub_idx"].append(torch.from_numpy(neighbors[:len(sampled)])[None])
            inputs["interp_idx"].append(torch.from_numpy(nearest)[None])
            points = sampled
        result = model(inputs).softmax(-1)[0].cpu().numpy()
        used, first = np.unique(chosen, return_index=True)
        if reference:
            squared = ((xyz[used] - center)**2).sum(1)
            possibility[used] += (1 - squared / squared.max().clip(min=1e-12))**2
            scores[used] = .95 * scores[used] + .05 * result[first]
        else:
            scores[used] += result[first]
        visits[used] += 1
    remap = tree.query(coord, k=1, workers=4)[1] if reference else inverse
    return scores.argmax(1)[remap], S3DIS


@torch.inference_mode()
def main(cloud, assets, method, output, device, reference=False):
    torch.set_num_threads(6)
    torch.manual_seed(320)
    with np.load(cloud) as data:
        coord, color, normal = (data[key] for key in ("coord", "color", "normal"))
    start = perf_counter()
    if method == "ptv3":
        import point_transformer_v3 as ptv3
        from point_transformer_v3.weights import sha256_of

        preset = ptv3.PRESETS["ptv3_scannet"]
        weights = assets / "ptv3.pth"
        if sha256_of(weights) != preset.weights.sha256:
            raise ValueError("Unexpected official PTv3 checkpoint")
        model = ptv3.load("ptv3_scannet", weights=weights, head="scannet20", device=device)
        prediction = model.predict(coord, color, normal).argmax(1).cpu().numpy()
        classes = preset.heads["scannet20"].class_names
    else:
        infer = {"pointnet2": pointnet2, "randla": randla}[method]
        prediction, classes = infer(coord, color, assets, device, reference=reference)
    elapsed = perf_counter() - start
    if prediction.shape != (len(coord),) or not np.isin(prediction, np.arange(len(classes))).all():
        raise ValueError("Expected one valid category for every source point")
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "label.npy", prediction.astype("uint8"))
    summary = dict(method=method, device=device, reference=reference, seconds=elapsed,
                   points=len(coord), classes=classes,
                   counts=np.bincount(prediction, minlength=len(classes)).tolist())
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("method", choices=("ptv3", "pointnet2", "randla"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference", action="store_true",
                        help="Use reference-style block voting and reprojection for S3DIS models")
    main(**vars(parser.parse_args()))
