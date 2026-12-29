"""Paired geometry diagnostics using only sensor data to define the regions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from score_mid360_lidar import read_split, summarize_depth, write_csv, write_json
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


def edge_sides(uv, z, radius):
    # Retain mixed layers as a separate class if near and far neighbors both exist.
    pairs = cKDTree(uv).query_pairs(radius, output_type="ndarray")
    a, b = pairs.T
    keep = np.abs(z[a] - z[b]) > np.maximum(1., .15 * np.minimum(z[a], z[b]))
    a, b = a[keep], b[keep]
    near = np.zeros(len(z), dtype=bool)
    far = near.copy()
    near[np.where(z[a] < z[b], a, b)] = True
    far[np.where(z[a] < z[b], b, a)] = True
    return near.astype(int) + 2 * far


def scan_count(data, train, points):
    packets = [np.fromfile(data / "training_packets" / (name + ".bin"),
                           "<f4", offset=68).reshape(-1, 9)[:, :3] for name in train]
    scans = np.repeat(np.arange(len(train)), list(map(len, packets)))
    tree = cKDTree(np.concatenate(packets))
    counts = np.zeros(len(points), dtype=int)
    for i in range(0, len(points), 4096):
        hits = tree.query_ball_point(points[i:i+4096], .10, workers=4)
        for j, ids in enumerate(hits):
            counts[i+j] = len(np.unique(scans[ids]))
    return counts


def collect(data, out):
    train, names = read_split(data)
    sparse = out / "data/sparse/0"
    intr, = read_intrinsics_binary(str(sparse / "cameras.bin")).values()
    poses = {v.name: v for v in read_extrinsics_binary(str(sparse / "images.bin")).values()}
    fx, fy, cx, cy = intr.params
    world, truth, edge, narrow, wide = [], [], [], [], []
    for name in names:
        with np.load(data / "test_depth" / (name + ".npz")) as r:
            uv, z = r["uv"], r["z"]
        truth.append(z)
        for sides, radius in ((edge, 12), (narrow, 8), (wide, 16)):
            sides.append(edge_sides(uv, z, radius))
        xy = (uv + .5 - [cx, cy]) / [fx, fy]
        pose = poses[name]
        world.append((np.column_stack([xy * z[:, None], z]) - pose.tvec) @ qvec2rotmat(pose.qvec))
    support = scan_count(data, train, np.concatenate(world))
    sizes = list(map(len, truth))
    frame = np.repeat(np.arange(len(names)), sizes)
    z = np.concatenate(truth)
    layers = np.concatenate(edge)
    sparse_quartile = np.zeros(len(z), dtype=bool)
    thresholds = {}
    for low, high in [(1, 5), (5, 10), (10, 20), (20, 40)]:
        band = (z >= low) & (z < high)
        cut = int(np.quantile(support[band], .25, method="lower"))
        thresholds[f"{low}-{high}"] = cut
        sparse_quartile |= band & (support <= cut)
    masks = dict(all=np.ones(len(z), bool), near=z < 20, far=z >= 20,
                 sparse=sparse_quartile, sparse_far=sparse_quartile & (z >= 20),
                 at_most_two=support <= 2, unsupported=support == 0, dense=~sparse_quartile,
                 edge=layers > 0, foreground=layers == 1, background=layers == 2,
                 background_far=(layers == 2) & (z >= 20), mixed=layers == 3,
                 edge8=np.concatenate(narrow) > 0, edge16=np.concatenate(wide) > 0)
    np.savez_compressed(out / "regions.npz", frame=frame, depth=z, support=support, layers=layers,
                        sparse=sparse_quartile)
    return names, sizes, frame, z, thresholds, masks


def audit(data, out):
    names, sizes, frame, z, thresholds, masks = collect(data, out)
    d, a, reports = {}, {}, []
    for mode in ("off", "on"):
        with np.load(out / mode / "test/rays.npz") as rays:
            if rays["names"].tolist() != names or rays["counts"].tolist() != sizes:
                raise ValueError("Test ray order mismatch")
            d[mode], a[mode] = rays["depth"], rays["alpha"]
        report = json.loads((out / mode / "depth-training.json").read_text())
        assert report["steps"] == 999 and report["weight"] == .25
        assert not any(v["completed_samples"] for v in report["levels"])
        reports.append([(v["camera_visits"], v["measured_samples"]) for v in report["levels"]])
    assert reports[0] == reports[1]
    valid = np.logical_and.reduce([(a[m] >= .5) & np.isfinite(d[m]) & (d[m] > 0) for m in d])
    n = len(names)
    # Paired circular block bootstrap on consecutive held-out frames, not IID rays.
    starts = np.random.default_rng(293).integers(n, size=(2000, (n+7)//8))
    draw = ((starts[:, :, None] + np.arange(8)) % n).reshape(len(starts), -1)[:, :n]
    summary, rows = {}, []
    for region, mask in masks.items():
        result = summarize_depth(z[mask], {m: d[m][mask] for m in d}, {m: a[m][mask] for m in d}, .5)
        keep = mask & valid
        count = np.bincount(frame[keep], minlength=n)
        denom = count[draw].sum(1)
        for power, key in [(1, "mae"), (2, "rmse")]:
            totals = {}
            for mode in d:
                err = np.abs(d[mode][keep].astype(float) - z[keep])
                totals[mode] = np.bincount(frame[keep], weights=err**power, minlength=n)
            draws = [(totals[m][draw].sum(1)/denom)**(1/power) for m in ("off", "on")]
            result[key + "_on_minus_off_ci_cm"] = np.percentile(
                (draws[1]-draws[0])*100, [2.5, 97.5]).tolist()
            result[key + "_on_wins"] = int((totals["on"] < totals["off"]).sum())
            if power == 1:
                for i in np.flatnonzero(count):
                    rows.append(dict(region=region, frame=names[i], count=count[i],
                                     **{m: totals[m][i]/count[i] for m in totals}))
        result["frames"] = int((count > 0).sum())
        summary[region] = result
    write_csv(out / "region-frames.csv", rows)
    write_json(out / "regions.json", dict(support_cut=thresholds, regions=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.data, args.out)
