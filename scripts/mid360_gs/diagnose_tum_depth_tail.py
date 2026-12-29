"""Measure which TUM held-out rays and frames dominate depth squared error."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


THRESHOLDS_M = (.10, .20, .50, 1.)


def load_frame(data, predictions, frame, protocol):
    with Image.open(data / "test_depth" / frame) as image:
        gt = np.asarray(image, dtype=np.float32) / protocol["depth_scale"]
    near, far = protocol["depth_range"]
    valid = (gt >= near) & (gt <= far)
    depth = np.load(predictions / f"{frame}.npy", allow_pickle=False)
    if depth.shape != gt.shape:
        raise ValueError(f"Prediction dimensions do not match Kinect frame {frame}")
    covered = valid & (depth > 0) & np.isfinite(depth)
    missing = valid & ~covered
    return gt, depth, valid, covered, missing


def depth_edges(gt, valid):
    edges = np.zeros_like(valid)
    for left, right in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        transition = valid[left] & valid[right] & (np.abs(gt[left] - gt[right]) >= .15)
        edges[left] |= transition
        edges[right] |= transition
    return np.asarray(Image.fromarray(edges.astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0


def squares(values):
    return float(np.square(values, dtype=np.float64).sum())


def analyze(data, output, models):
    protocol = json.loads((data / "protocol.json").read_text())
    frames = (data / "test.txt").read_text().splitlines()
    far = protocol["depth_range"][1]
    output.mkdir(parents=True)
    report = {}
    all_rows = []
    for method, predictions in models.items():
        rows, covered_errors = [], []
        for frame in frames:
            gt, depth, valid, covered, missing = load_frame(data, predictions, frame, protocol)
            signed = depth - gt
            residual = np.abs(signed[covered])
            covered_errors.append(residual)
            edge = depth_edges(gt, valid) & covered
            error_sq = squares(residual)
            missing_sq = squares(far - gt[missing])
            large = covered & (np.abs(signed) > .5)
            rows.append(dict(method=method, frame=frame, valid=int(valid.sum()), covered=int(covered.sum()),
                             covered_sq=error_sq, missing_sq=missing_sq, total_sq=error_sq + missing_sq,
                             covered_abs=float(residual.sum(dtype=np.float64)), edge_pixels=int(edge.sum()),
                             edge_sq=squares(signed[edge]), tail_pixels=int(large.sum()),
                             tail_edge_pixels=int((edge & large).sum()), tail_far_pixels=int((large & (signed > 0)).sum())))
        error = np.concatenate(covered_errors)
        covered_sq = sum(row["covered_sq"] for row in rows)
        missing_sq = sum(row["missing_sq"] for row in rows)
        total_sq = covered_sq + missing_sq
        valid_count = sum(row["valid"] for row in rows)
        top_covered = sorted(rows, key=lambda row: row["covered_sq"], reverse=True)[:5]
        top_missing = sorted(rows, key=lambda row: row["missing_sq"], reverse=True)[:5]
        summary = dict(valid=valid_count, covered=len(error), missing=valid_count - len(error),
                       covered_mae=float(error.mean(dtype=np.float64)),
                       covered_rmse=(covered_sq / len(error)) ** .5,
                       penalized_rmse=(total_sq / valid_count) ** .5, missing_sse_share=missing_sq / total_sq,
                       edge_pixel_share=sum(row["edge_pixels"] for row in rows) / len(error),
                       edge_sse_share=sum(row["edge_sq"] for row in rows) / covered_sq,
                       tail_edge_share=sum(row["tail_edge_pixels"] for row in rows) / max(1, sum(row["tail_pixels"] for row in rows)),
                       tail_behind_gt_share=sum(row["tail_far_pixels"] for row in rows) / max(1, sum(row["tail_pixels"] for row in rows)),
                       worst_covered=top_covered, worst_missing=top_missing,
                       top_five_covered_sse_share=sum(row["covered_sq"] for row in top_covered) / covered_sq)
        percentiles = [50, 90, 95, 99, 99.9]
        summary["quantiles_m"] = dict(zip(percentiles, np.percentile(error, percentiles).tolist(), strict=True))
        summary["thresholds"] = {}
        for threshold in THRESHOLDS_M:
            above = error[error > threshold]
            summary["thresholds"][threshold] = dict(pixels=len(above), covered_share=len(above) / len(error),
                                                   covered_sse_share=squares(above) / covered_sq)
        report[method] = summary
        all_rows.extend(rows)
        worst = {top_covered[0]["frame"], top_missing[0]["frame"]}
        for frame in sorted(worst):
            gt, depth, valid, covered, missing = load_frame(data, predictions, frame, protocol)
            with Image.open(data / "images" / frame) as rgb:
                np.savez_compressed(output / f"{method}-{Path(frame).stem}.npz", rgb=np.asarray(rgb.convert("RGB")),
                                    covered_error=np.where(covered, np.abs(depth - gt), np.nan),
                                    missing=missing, valid=valid)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", metavar="NAME=EXPORTED_DEPTH_DIR", nargs="+")
    args = parser.parse_args()
    analyze(args.data, args.output, {name: Path(path) for name, path in (item.split("=", 1) for item in args.models)})
