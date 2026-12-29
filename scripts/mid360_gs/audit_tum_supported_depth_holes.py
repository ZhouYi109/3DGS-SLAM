"""Compare depth completion in naturally missing pixels with nearby measured views."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label, minimum_filter
from scipy.spatial import cKDTree

from compare_tum_depth_completion import frames, save_json


PROTOCOL = {
    "main": (5, 1),
    "hole_3px": (3, 1),
    "hole_8px": (8, 1),
    "two_views": (5, 2),
}
METHODS = ("spnet", "mapanything")
MIN_HOLE_AREA = 64
SUPPORT_PIXELS = 8
SUPPORT_DEPTH_M = .03


def neighbor_matches(reference_points, warp, k, measured):
    """Check visible local support without consulting either model's predictions."""
    xyz = reference_points @ warp[:3, :3].T + warp[:3, 3]
    z = xyz[:, 2]
    front = z > 0
    uv = xyz[:, :2] / np.where(front, z, 1)[:, None]
    uv = uv * np.array([k[0, 0], k[1, 1]]) + k[:2, 2]
    x, y = np.rint(uv).astype(np.intp).T
    valid = front & (x >= 0) & (y >= 0) & (x < measured.shape[1]) & (y < measured.shape[0])
    indices = np.flatnonzero(valid)
    my, mx = np.nonzero(np.isfinite(measured) & (measured > 0))
    if len(indices) == 0 or len(mx) < 2:
        return indices[:0], x[:0], y[:0], z[:0], z[:0]
    # Search in pixel and depth coordinates together, then enforce both tolerances.
    pixel_scale = SUPPORT_PIXELS
    depth_scale = SUPPORT_DEPTH_M
    anchor_uv = np.column_stack((mx, my))
    tree = cKDTree(np.column_stack((anchor_uv / pixel_scale, measured[my, mx] / depth_scale)))
    query = np.column_stack((uv[indices] / pixel_scale, z[indices] / depth_scale))
    distance, handles = tree.query(query, k=min(8, len(mx)), distance_upper_bound=np.sqrt(2))
    safe = np.minimum(handles, len(mx) - 1)
    delta_uv = anchor_uv[safe] - uv[indices, None]
    delta_z = measured[my[safe], mx[safe]] - z[indices, None]
    supported = (np.isfinite(distance) & (np.sum(delta_uv**2, axis=-1) <= pixel_scale**2)
                 & (np.abs(delta_z) <= depth_scale)).sum(axis=1) >= 2

    # Reject an observed closer surface in the immediate projection neighborhood.
    frontmost = minimum_filter(np.where(measured > 0, measured, np.inf), size=3)
    supported &= frontmost[y[indices], x[indices]] >= z[indices] - depth_scale
    take = indices[supported]
    # Convert a context z error at fixed correspondence into target-camera z.
    context_ray = xyz[take] / z[take, None]
    target_z_per_context_z = context_ray @ warp[:3, 2]
    return take, x[take], y[take], z[take], target_z_per_context_z


def accumulate(delta, valid, prefix):
    delta = np.asarray(delta[valid], dtype=np.float64)
    return {prefix + "_count": len(delta),
            prefix + "_abs": float(np.abs(delta).sum()),
            prefix + "_sq": float(np.dot(delta, delta)),
            prefix + "_within_3cm": int((np.abs(delta) <= .03).sum())}


def valid_depth(array):
    return np.isfinite(array) & (array > 0)


def score_frame(data, old_inputs, context_inputs, predictions, row, k, poses, scale, near, far):
    frame = row["frame"]
    target_sparse = np.load(old_inputs / f"{frame}.npy")
    context_sparse = np.load(context_inputs / f"{frame}.npy")
    with Image.open(data / "test_depth" / frame) as image:
        gt = np.asarray(image, dtype=np.float32) / scale
    distance = distance_transform_edt(target_sparse == 0)
    hole_masks = {}
    for minimum_distance in sorted({settings[0] for settings in PROTOCOL.values()}):
        interior = distance >= minimum_distance
        connected, _ = label(interior, structure=np.ones((3, 3), dtype=np.uint8))
        area = np.bincount(connected.ravel())[connected]
        hole_masks[minimum_distance] = interior & (area >= MIN_HOLE_AREA)
    base = hole_masks[3] & (gt >= near) & (gt <= far)
    y, x = np.nonzero(base)
    reference = gt[y, x]
    points = np.column_stack(((x-k[0, 2])/k[0, 0], (y-k[1, 2])/k[1, 1], np.ones(len(x))))
    points *= reference[:, None]
    target_pose = poses[frame]
    context_names = row["sources"][:3]
    target_pred = {method: np.load(path / f"{frame}.npy")[y, x] for method, path in predictions.items()}
    context_pred = {method: np.load(path / "context" / f"{frame}.npy")
                    for method, path in predictions.items()}
    support_count = np.zeros(len(y), dtype=np.uint8)
    pairs = []
    for j, name in enumerate(context_names):
        warp = np.linalg.solve(poses[name], target_pose)
        idx, xx, yy, z, slope = neighbor_matches(points, warp, k, context_sparse[j])
        support_count[idx] += 1
        errors, valid = {}, {}
        for method in METHODS:
            prediction = context_pred[method][j, yy, xx]
            target = target_pred[method][idx]
            valid[method] = valid_depth(target) & valid_depth(prediction)
            errors[method] = target - (reference[idx] + (prediction - z) * slope)
        pairs.append((idx, errors, valid))

    reports = []
    valid_target = {method: valid_depth(target_pred[method]) for method in METHODS}
    all_valid = valid_target["spnet"] & valid_target["mapanything"]
    for protocol, (minimum_distance, minimum_views) in PROTOCOL.items():
        hole = hole_masks[minimum_distance][y, x]
        keep = hole & (support_count >= minimum_views)
        for method in METHODS:
            delta = target_pred[method] - reference
            result = dict(frame=frame, protocol=protocol, method=method,
                          hole_pixels=int(hole.sum()), eligible_pixels=int(keep.sum()),
                          pair_candidates=0, pair_covered=0)
            result.update(accumulate(delta, keep & valid_target[method], "own"))
            result.update(accumulate(delta, keep & all_valid, "common"))
            for idx, errors, valid in pairs:
                in_region = keep[idx]
                result["pair_candidates"] += int(in_region.sum())
                result["pair_covered"] += int((in_region & valid[method]).sum())
                both = in_region & valid["spnet"] & valid["mapanything"]
                for key, value in accumulate(errors[method], both, "cross").items():
                    result[key] = result.get(key, 0) + value
            reports.append(result)
    return reports


def finish_stats(rows):
    summed = {key: sum(row[key] for row in rows) for key in rows[0]
              if key not in {"frame", "protocol", "method"}}
    result = {key: summed[key] for key in ("hole_pixels", "eligible_pixels", "pair_candidates")}
    result["frames_with_region"] = sum(row["eligible_pixels"] > 0 for row in rows)
    for label, denominator in (("own", "eligible_pixels"), ("common", "eligible_pixels"),
                               ("cross", "pair_candidates")):
        n = summed[label + "_count"]
        total = summed[denominator]
        result[label] = {
            "count": n,
            "coverage": n / total if total else None,
            "mae_m": summed[label + "_abs"] / n if n else None,
            "rmse_m": (summed[label + "_sq"] / n)**.5 if n else None,
            "within_3cm": summed[label + "_within_3cm"] / n if n else None,
        }
    result["own_cross_coverage"] = (summed["pair_covered"] / summed["pair_candidates"]
                                    if summed["pair_candidates"] else None)
    return result


def compare_paired(spnet, mapanything):
    # Resample blocks of six consecutive targets to keep nearby views together.
    def block_totals(rows, label):
        values = np.array([[row[f"{label}_{key}"] for key in ("count", "abs", "sq")]
                           for row in rows], dtype=np.float64)
        return np.array([chunk.sum(axis=0) for chunk in np.array_split(values, 12)])

    rng = np.random.default_rng(288)
    picks = rng.integers(0, 12, size=(5000, 12))
    out = {}
    for label in ("common", "cross"):
        if not sum(row[label + "_count"] for row in spnet):
            continue
        first, second = (block_totals(rows, label)[picks].sum(axis=1) for rows in (spnet, mapanything))
        valid = (first[:, 0] > 0) & (second[:, 0] > 0)
        first, second = first[valid], second[valid]
        mae_delta = second[:, 1] / second[:, 0] - first[:, 1] / first[:, 0]
        rmse_delta = np.sqrt(second[:, 2] / second[:, 0]) - np.sqrt(first[:, 2] / first[:, 0])
        out[label] = {
            "mae_delta_ci_m": np.quantile(mae_delta, [.025, .975]).tolist(),
            "rmse_delta_ci_m": np.quantile(rmse_delta, [.025, .975]).tolist(),
            "frames_mapanything_lower_mae": sum(b[label + "_abs"] < a[label + "_abs"]
                                                for a, b in zip(spnet, mapanything)),
            "frames_mapanything_lower_rmse": sum(b[label + "_sq"] < a[label + "_sq"]
                                                 for a, b in zip(spnet, mapanything)),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "old_inputs", "context_inputs", "spnet", "mapanything", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    params = json.loads((args.data / "protocol.json").read_text())
    inputs = json.loads((args.old_inputs / "inputs.json").read_text())
    k = np.array(inputs["intrinsics"])
    poses = {name: np.array(pose) for name, pose in inputs["poses"].items()}
    predictions = {method: getattr(args, method) for method in METHODS}
    targets = frames(args.data, "test")
    if len(targets) != 72 or set(targets) != {row["frame"] for row in inputs["frames"]}:
        raise ValueError("Expected the original 72 held-out targets")
    by_name = {row["frame"]: row for row in inputs["frames"]}
    near, far = params["depth_range"]
    rows = []
    for frame in targets:
        rows.extend(score_frame(args.data, args.old_inputs, args.context_inputs, predictions,
                                by_name[frame], k, poses, params["depth_scale"], near, far))
    summary = dict(protocols={}, timing={method: json.loads((path / "timing.json").read_text())
                                         for method, path in predictions.items()})
    for protocol in PROTOCOL:
        groups = {method: [row for row in rows if row["method"] == method and row["protocol"] == protocol]
                  for method in METHODS}
        summary["protocols"][protocol] = {method: finish_stats(group) for method, group in groups.items()}
        summary["protocols"][protocol]["paired"] = compare_paired(groups["spnet"], groups["mapanything"])
    summary["audit_s"] = perf_counter() - started
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "summary.json", summary)
    with (args.output / "per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
