"""Score E293 and E295 on the same held-out MID360 returns."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(baselines, experiments):
    first = baselines[0]
    with np.load(first / "regions.npz") as data:
        regions = dict(data)
    z, layers, sparse = regions["depth"], regions["layers"], regions["sparse"]
    cameras = (first / "off/cameras.json").read_bytes()
    with np.load(first / "off/test/rays.npz") as data:
        names, counts = data["names"], data["counts"]
    if not np.array_equal(np.repeat(np.arange(len(names)), counts), regions["frame"]):
        raise ValueError("The archived region order differs from the evaluation rays")

    joint = np.ones(len(z), dtype=bool)
    residuals, reports = [], []
    for baseline, experiment in zip(baselines, experiments, strict=True):
        residuals_for_round, results_for_round, candidates = [], {}, []
        for label, run, mode in zip("ABCD", (baseline, baseline, experiment, experiment),
                                    ("off", "on", "c", "d"), strict=True):
            arm = run / mode
            if (arm / "cameras.json").read_bytes() != cameras:
                raise ValueError(f"Camera mismatch in {arm}")
            with np.load(arm / "test/rays.npz") as data:
                pred, alpha = data["depth"].astype(float), data["alpha"]
                if not np.array_equal(data["names"], names) or not np.array_equal(data["counts"], counts):
                    raise ValueError(f"Held-out ray order mismatch in {arm}")
            valid = (alpha >= .5) & np.isfinite(pred) & (pred > 0)
            joint &= valid
            residuals_for_round.append((pred - z) * 100)
            depth = json.loads((arm / "depth-training.json").read_text())
            candidates.append([(v["camera_visits"], v["measured_samples"]) for v in depth["levels"]])
            completion_count = sum(v["completed_samples"] for v in depth["levels"])
            if depth["weight"] != .25 or depth["steps"] != 999 or (completion_count > 0) != (label in "CD"):
                raise ValueError(f"Depth training mismatch in {arm}")
            if depth.get("completion_weight") != (.05 if label == "D" else None):
                raise ValueError(f"Incorrect completion weight in {arm}")
            results_for_round[label] = dict(
                **json.loads((arm / "test/rgb.json").read_text()),
                train_s=float((arm / "train.seconds").read_text()),
                test_s=float((arm / "test.seconds").read_text()),
                total_s=float((run / f"{mode}.seconds").read_text()),
                coverage=float(valid.mean()), depth_training=depth,
            )
        if not all(row == candidates[0] for row in candidates):
            raise ValueError("Training scan or measured sample count mismatch")
        residuals.append(residuals_for_round)
        reports.append(results_for_round)
    residuals = np.array(residuals)
    errors = np.abs(residuals)
    frame_ids = regions["frame"]
    influence = np.bincount(frame_ids[joint], (errors[0, 0] - errors[0, 1])[joint])
    largest = np.abs(influence).argmax()
    masks = dict(all=joint, near=z < 20, far=z >= 20, sparse=sparse, sparse_far=sparse & (z >= 20),
                 no_support=regions["support"] == 0, edge=layers > 0, foreground=layers == 1,
                 background=layers == 2, background_far=(layers == 2) & (z >= 20),
                 except_influential=frame_ids != largest)
    summary = {}
    for region, subset in masks.items():
        mask = subset & joint
        error = errors[:, :, mask]
        mae = error.mean(axis=2)
        rmse = np.sqrt((error**2).mean(axis=2))
        signed = residuals[:, :, mask]
        summary[region] = dict(rays=int(mask.sum()), mae_cm=mae.tolist(), rmse_cm=rmse.tolist(),
                               mean_mae_cm=mae.mean(0).tolist(), mean_rmse_cm=rmse.mean(0).tolist(),
                               mean_signed_error_cm=signed.mean(axis=(0, 2)).tolist(),
                               too_near_over_1m=(signed < -100).mean(axis=(0, 2)).tolist(),
                               too_far_over_1m=(signed > 100).mean(axis=(0, 2)).tolist())
    return dict(order=list("ABCD"), measured_rays=len(z), influential_frame=names[largest],
                rounds=reports, regions=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, nargs="+", required=True)
    parser.add_argument("--experiments", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.baselines, args.experiments), allow_nan=False, indent=2))
