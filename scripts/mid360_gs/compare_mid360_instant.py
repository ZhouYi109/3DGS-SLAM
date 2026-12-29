"""Summarize repeated paired runs, retaining the most influential frame in primary scores."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(run, reference, influential):
    with np.load(run / "regions.npz") as pack:
        if any(not np.array_equal(pack[key], value) for key, value in reference.items()):
            raise ValueError("Region definitions changed between runs")
    frame, z = reference["frame"], reference["depth"]
    pred, valid = [], np.ones(len(z), dtype=bool)
    for mode in ("off", "on"):
        with np.load(run / mode / "test/rays.npz") as rays:
            names = rays["names"].tolist()
            d = rays["depth"].astype(float)
            valid &= (rays["alpha"] >= .5) & np.isfinite(d) & (d > 0)
            pred.append(d)
    errors = np.abs(np.stack(pred) - z)
    if influential is None:
        delta = np.bincount(frame[valid], (errors[0]-errors[1])[valid])
        influential = names[np.abs(delta).argmax()]
    highlighted = frame == names.index(influential)
    masks = dict(all=valid, far=z >= 20, sparse=reference["sparse"], edge=reference["layers"] > 0,
                 foreground=reference["layers"] == 1, background=reference["layers"] == 2)
    stats = {}
    for key, mask in masks.items():
        for subset, select in (("primary", valid), ("excluded", ~highlighted), ("frame", highlighted)):
            keep = mask & select & valid
            if not keep.any():
                continue
            sample = errors[:, keep] * 100
            stats[key+"_"+subset] = dict(rays=int(keep.sum()), mae_cm=sample.mean(1).tolist(),
                                         rmse_cm=np.sqrt(np.mean(sample**2, axis=1)).tolist())
    return influential, stats, errors, valid, names


def aggregate(reference, errors, valid, frame_id):
    z, layers = reference["depth"], reference["layers"]
    sparse, support = reference["sparse"], reference["support"]
    masks = dict(all=valid, near=z < 20, far=z >= 20, sparse=sparse, sparse_far=sparse & (z >= 20),
                 at_most_two=support <= 2, unsupported=support == 0, edge=layers > 0,
                 foreground=layers == 1, background=layers == 2,
                 background_far=(layers == 2) & (z >= 20), excluded=reference["frame"] != frame_id)
    stats = {}
    for key, mask in masks.items():
        values = errors[:, :, valid & mask] * 100
        mae = values.mean(2)
        rmse = np.sqrt((values**2).mean(2))
        stats[key] = dict(rays=values.shape[2], mae_cm=mae.tolist(), rmse_cm=rmse.tolist(),
                          mean_mae_cm=mae.mean(0).tolist(), mean_rmse_cm=rmse.mean(0).tolist())
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    with np.load(args.runs[0] / "regions.npz") as data:
        ref = dict(data)
    result, name, errors, masks = {}, None, [], []
    first = args.runs[0]
    cameras = (first / "off/cameras.json").read_bytes()
    for directory in args.runs:
        for mode in ("off", "on"):
            if (directory / mode / "cameras.json").read_bytes() != cameras:
                raise ValueError("Camera metadata mismatch")
        name, result[directory.name], err, valid, names = summarize(directory, ref, name)
        errors.append(err)
        masks.append(valid)
    shared = aggregate(ref, np.stack(errors), np.logical_and.reduce(masks), names.index(name))
    print(json.dumps(dict(influential_frame=name, order=["off", "on"], stats=result, shared=shared), indent=2))
