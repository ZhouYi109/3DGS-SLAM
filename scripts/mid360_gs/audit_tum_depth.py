"""Separate covered-ray error from the missing-ray penalty on frozen TUM maps."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from score_tum_rgbd import load_cloud, load_native, rasterization, tensor
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


def totals(error, mask):
    selected = error[mask].double()
    return torch.stack((mask.sum().double(), selected.sum(), selected.square().sum()))


def summarize(row, prefix):
    n = row[f"{prefix}_n"]
    return dict(pixels=int(n), mae_m=row[f"{prefix}_abs"] / n,
                rmse_m=(row[f"{prefix}_sq"] / n) ** .5) if n else dict(pixels=0, mae_m=None, rmse_m=None)


def export_covered_depth(output, method, frame, depth, opacity):
    covered = (depth > 0) & torch.isfinite(depth) & (opacity >= .5)
    np.save(output / method / f"{frame}.npy", torch.where(covered, depth, 0.).cpu().numpy())


@torch.no_grad()
def audit(data, output, models, native=None, export_depth=False):
    protocol = json.loads((data / "protocol.json").read_text())
    frames = (data / "test.txt").read_text().splitlines()
    train = (data / "train.txt").read_text().splitlines()
    assert len(frames) == protocol["test"] and len(train) == protocol["train"] and not set(frames) & set(train)
    registered = {v.name: v for v in read_extrinsics_binary(str(data / "sparse/0/images.bin")).values()}
    intr, = read_intrinsics_binary(str(data / "sparse/0/cameras.bin")).values()
    fx, fy, cx, cy = intr.params
    intrinsics = tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    near, far = protocol["depth_range"]
    native = native or {}
    if models.keys() & native.keys():
        raise ValueError("PLY and native method names must be distinct")
    scenes, load_s = {}, dict.fromkeys((*models, *native), 0.)
    elapsed_s = dict.fromkeys(load_s, 0.)
    for name, path in models.items():
        started = perf_counter()
        scenes[name] = load_cloud(path)
        if export_depth:
            torch.cuda.synchronize()
            load_s[name] = perf_counter() - started
    if export_depth:
        output.mkdir(parents=True, exist_ok=False)
        for name in load_s:
            (output / "depth" / name).mkdir(parents=True)
    rows = []
    for frame in frames:
        camera = registered[frame]
        view = torch.eye(4, device="cuda")
        view[:3, :3] = tensor(qvec2rotmat(camera.qvec))
        view[:3, 3] = tensor(camera.tvec)
        with Image.open(data / "test_depth" / frame) as depth:
            gt = tensor(np.asarray(depth, dtype="f4")) / protocol["depth_scale"]
        valid = (gt >= near) & (gt <= far)
        by_method = {}
        common = valid.clone()
        predictions = {}
        for name, (scene, degree) in scenes.items():
            started = perf_counter()
            rendered, alpha, _ = rasterization(**scene, viewmats=view[None], Ks=intrinsics,
                                                width=intr.width, height=intr.height, sh_degree=degree,
                                                packed=True, render_mode="RGB+ED", eps2d=.3)
            predictions[name] = (rendered[0, ..., 3], alpha[0, ..., 0])
            if export_depth:
                export_covered_depth(output / "depth", name, frame, *predictions[name])
                elapsed_s[name] += perf_counter() - started
        for name, path in native.items():
            started = perf_counter()
            _, depth, opacity = load_native(path, frame)
            predictions[name] = (depth, opacity)
            if export_depth:
                export_covered_depth(output / "depth", name, frame, depth, opacity)
                elapsed_s[name] += perf_counter() - started
        for name, (depth, opacity) in predictions.items():
            finite = valid & torch.isfinite(depth) & (depth > 0)
            covered = finite & (opacity >= .5)
            common &= covered
            by_method[name] = (depth, opacity, finite, covered)
        for name, (depth, opacity, finite, covered) in by_method.items():
            error = (depth - gt).abs()
            masks = dict(
                covered_alpha50=(error, covered),
                covered_alpha25=(error, finite & (opacity >= .25)),
                covered_alpha10=(error, finite & (opacity >= .10)),
                common_alpha50=(error, common),
                missing_alpha50=(far-gt, valid & ~covered),
                all_with_penalty=(torch.where(covered, error, far-gt), valid),
            )
            values = torch.stack([totals(e, m) for e, m in masks.values()]).cpu().tolist()
            stats = {f"{key}_{field}": value for key, vector in zip(masks, values, strict=True)
                     for field, value in zip(("n", "abs", "sq"), vector, strict=True)}
            rows.append(dict(frame=frame, method=name, **stats))
    if export_depth:
        for name, seconds in elapsed_s.items():
            timing = dict(frames=len(frames), model_load_s=load_s[name],
                          depth_export_s=seconds, wall_s=load_s[name] + seconds,
                          source="native_cache" if name in native else "frozen_ply")
            (output / "depth" / name / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output / "per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = {}
    for name in (*scenes, *native):
        selected = [row for row in rows if row["method"] == name]
        summed = {key: sum(row[key] for row in selected) for key in stats}
        report[name] = {key: summarize(summed, key) for key in masks}
        report[name]["missing_contribution_m"] = summed["missing_alpha50_abs"] / summed["all_with_penalty_n"]
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", metavar="NAME=PLY", nargs="+")
    parser.add_argument("--native", metavar="NAME=DIR", action="append", default=[])
    parser.add_argument("--export-depth", action="store_true",
                        help="Export alpha-qualified depth maps for a separate pixel-mask audit")
    args = parser.parse_args()
    models = {name: Path(path) for name, path in (pair.split("=", 1) for pair in args.models)}
    native = {name: Path(path) for name, path in (pair.split("=", 1) for pair in args.native)}
    audit(args.data, args.output, models, native, export_depth=args.export_depth)
