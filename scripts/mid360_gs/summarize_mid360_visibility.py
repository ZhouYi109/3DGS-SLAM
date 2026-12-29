"""Summarize MID360 projection agreement and score existing Gaussian maps by evidence."""
import argparse
import json
from pathlib import Path

import numpy as np


def triplet(state, mask):
    return np.bincount(state[mask], minlength=3).tolist()


def score(errors, common, mask):
    values = errors[:, common & mask]
    if not values.size:
        return dict(rays=0)
    return dict(rays=values.shape[1], mae_cm=np.abs(values).mean(1).tolist(),
                rmse_cm=np.sqrt(np.mean(values**2, axis=1)).tolist(),
                too_near_over_1m=(values < -100).mean(1).tolist(),
                too_far_over_1m=(values > 100).mean(1).tolist())


def summarize(source, baselines, experiments, score_radius):
    with np.load(source / "visibility.npz") as pack:
        data = dict(pack)
    names, z, frame = (data[key] for key in ("names", "z", "frame"))
    with np.load(baselines[0] / "regions.npz") as pack:
        if not np.array_equal(z, pack["depth"]) or not np.array_equal(frame, pack["frame"]):
            raise ValueError("Sensor region mask order mismatch")
        layers, sparse = pack["layers"], pack["sparse"]
    masks = dict(all=np.ones(len(z), dtype=bool), far=z >= 20, sparse=sparse, edge=layers > 0,
                 edge_near=layers == 1, edge_far=layers == 2)
    summary = {}
    for i, radius in enumerate(data["radius"]):
        camera, end, start, mid = (data[key][i] for key in ("camera", "lidar_end", "lidar_start", "lidar_mid"))
        invariant = (end == start) & (end == mid)
        lidar = np.where(invariant, end, 0)
        summary[int(radius)] = {
            key: dict(rays=int(mask.sum()), camera=triplet(camera, mask),
                      lidar_end=triplet(end, mask), lidar_stable=triplet(lidar, mask),
                      camera_lidar=np.bincount((3*camera + lidar)[mask], minlength=9).reshape(3, 3).tolist(),
                      lidar_changes=int(np.count_nonzero(mask & ~invariant)))
            for key, mask in masks.items()}
    index = data["radius"].tolist().index(score_radius)
    camera = data["camera"][index]
    common = np.ones(len(z), dtype=bool)
    all_errors = []
    for baseline, experiment in zip(baselines, experiments, strict=True):
        errors = []
        for run, mode in zip((baseline, baseline, experiment, experiment), ("off", "on", "c", "d"), strict=True):
            with np.load(run / mode / "test/rays.npz") as rays:
                if (not np.array_equal(rays["names"], names) or
                        not np.array_equal(rays["counts"], np.bincount(frame))):
                    raise ValueError("Held-out ray order mismatch")
                pred, alpha = rays["depth"].astype(float), rays["alpha"]
            common &= (alpha >= .5) & np.isfinite(pred) & (pred > 0)
            errors.append((pred-z)*100)
        all_errors.append(errors)
    all_errors = np.array(all_errors).transpose(1, 0, 2)
    scored = {
        key: score(all_errors.reshape(-1, len(z)), common, mask)
        for key, mask in dict(cam_supported=camera == 1, cam_occluded=camera == 2,
                              cam_unknown=camera == 0,
                              far_supported=(camera == 1) & (z >= 20),
                              far_occluded=(camera == 2) & (z >= 20)).items()}
    return dict(state_order=["unknown", "supported", "occluded"], radius_px=summary,
                score_radius_px=score_radius,
                landmark_scores=scored, score_order=[list("ABCD"), list(range(1, len(baselines)+1))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--baselines", nargs="+", type=Path, required=True)
    parser.add_argument("--experiments", nargs="+", type=Path, required=True)
    parser.add_argument("--score-radius", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(summarize(args.source, args.baselines, args.experiments, args.score_radius),
                     allow_nan=False, indent=2))
