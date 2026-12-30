"""Compare semantic and measured-surface evidence at a fixed move count."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ob_cob_baseline import evaluate
from ob_rigid_baselines import camera, transfer
from run_ob_baselines import sync


def samples(cloud):
    centers = cloud["means"].cpu().numpy()
    quats = cloud["quats"].cpu().numpy()[:, [1, 2, 3, 0]]
    axes = Rotation.from_quat(quats).as_matrix()
    offsets = np.swapaxes(axes * cloud["scales"].cpu().numpy()[:, None, :], 1, 2)
    return np.concatenate((centers[:, None], centers[:, None] + offsets,
                           centers[:, None] - offsets), axis=1)


def view_evidence(points, visit, masks, tolerance):
    semantic = np.zeros(points.shape[:2], dtype=np.float32)
    geometry = np.zeros_like(semantic)
    xyz = points.reshape(-1, 3)
    height, width = masks.shape[1:]
    for index, mask in enumerate(masks):
        xy, z = camera(visit, index).project(xyz)
        inside = (z > .15) & (xy >= 0).all(1) & (xy <= [width - 1, height - 1]).all(1)
        ids = np.flatnonzero(inside)
        x, y = np.rint(xy[ids]).astype(np.intp).T
        if mask.any():
            fg = mask.astype(np.uint8)
            signed = (cv2.distanceTransform(fg, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                      - cv2.distanceTransform(1 - fg, cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
            semantic.ravel()[ids] += np.clip(signed[y, x] / 2., -1., 1.)

        depth = visit["depth"][index, y, x]
        valid = np.isfinite(depth)
        # A sample behind the observed surface is occluded. Missing depth is unknown.
        error = depth[valid] - z[ids[valid]]
        surface = np.maximum(1. - np.abs(error) / tolerance, 0.)
        measured_free = error > tolerance
        geometry.ravel()[ids[valid]] += surface - measured_free

    weights = np.array([2., 1., 1., 1., 1., 1., 1.], dtype=np.float32) / 8
    return semantic @ weights / len(masks), geometry @ weights / len(masks)


def top_membership(score, count):
    order = np.argsort(-score, kind="stable")
    membership = np.zeros(len(order), dtype=bool)
    membership[order[:count]] = True
    return membership


def main(projects, output):
    from lpipsPyTorch import LPIPS

    start = perf_counter()
    parent = projects / "ObjectUpdate/runs/E259"
    sam = projects / "ObjectUpdate/runs/E260/sam2-v2"
    visits = [dict(np.load(parent / "input" / f"visit{i}.npz")) for i in (2, 3)]
    target = json.loads((parent / "input/protocol.json").read_text())["names"].index("004_sugar_box")
    reference = np.load(sam / "labels.npy") == target
    motion = np.stack((np.eye(4), np.load(parent / "result-v2/motions.npz")["rgbd"][target]))
    asset = np.load(projects / "COB-GS/Kitchen-scene2-0-004_sugar_box.npz")["xyz"]
    cloud = torch.load(parent / "result-v2/gaussians.pt", weights_only=True, map_location="cuda")
    with np.load(sam / "fit_masks.npz") as stored:
        masks = [stored[name] == target for name in ("old", "revisit")]
    fit = [int(visit["fit"]) for visit in visits]
    if not (len(reference) == len(cloud["means"]) and len(masks[0]) == fit[0] and len(masks[1]) == fit[1]):
        raise ValueError("The fixed map, masks and fit split must agree")
    output.mkdir(parents=True, exist_ok=False)

    with torch.no_grad():
        t = perf_counter()
        supports = samples(cloud)
        moved = transfer(supports.reshape(-1, 3), motion[1]).reshape(supports.shape)
        before_s, _ = view_evidence(supports, visits[0], masks[0], .015)
        stay_s, stay_g = view_evidence(supports, visits[1], masks[1], .015)
        move_s, move_g = view_evidence(moved, visits[1], masks[1], .015)
        sem = (before_s + move_s - stay_s) / 3.
        geom = (move_g - stay_g) / 2.
        combined = (sem + geom) / 2.
        count = int(reference.sum())
        selected = {
            "flash": reference,
            "semantic": top_membership(sem, count),
            "geometry": top_membership(geom, count),
            "joint": top_membership(combined, count),
        }
        assignment_s = sync(t)
        np.savez_compressed(output / "membership.npz", **selected)

        for visit in visits:
            visit["static_bg"] = visit["truth"] == 0
            visit["truth"] = (visit["truth"] == target).astype(np.uint8)
        lpips = LPIPS(net_type="vgg").cuda().eval()
        results, all_hits = {}, {}
        for name, chosen in selected.items():
            folder = output / name
            folder.mkdir()
            metrics, timing, hits = evaluate(folder, cloud, chosen.astype(np.int64), visits, motion, asset, lpips)
            all_hits[name] = hits
            results[name] = dict(metrics=metrics, timing_s=timing,
                                 selected_overlap_with_flash=int((chosen & reference).sum()))
            print(f"Scored {name} on {hits.shape[0]} revisit views", flush=True)
        for name, hits in all_hits.items():
            results[name]["only_correct_vs_flash"] = int((hits & ~all_hits["flash"]).sum())
            results[name]["regressions_vs_flash"] = int((~hits & all_hits["flash"]).sum())

    summary = dict(train=fit, test=[len(v["indices"]) - n for v, n in zip(visits, fit, strict=True)],
                   fit_frames=[v["indices"][:n].tolist() for v, n in zip(visits, fit, strict=True)],
                   test_frames=[v["indices"][n:].tolist() for v, n in zip(visits, fit, strict=True)],
                   gaussians=len(reference), moved=count, evidence_and_selection_s=assignment_s,
                   wall_s=sync(start), results=results)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.projects, args.output)
