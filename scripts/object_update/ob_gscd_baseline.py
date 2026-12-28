"""Run 3DGS-CD's automatic RGB change association and object PnP on E259."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from gsplat import rasterization
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from nerfstudio.scripts.change_det import ChangeDet
from nerfstudio.utils.effsam_utils import effsam_refine_masks
from nerfstudio.utils.img_utils import dilate_masks, split_masks


def render_inputs(data, cloud):
    count = int(data["fit"])
    poses = torch.as_tensor(data["poses"][:count], device="cuda", dtype=torch.float32)
    height, width = data["rgb"].shape[1:3]
    k = data["K"].copy()
    k[:2] *= width / data["depth"].shape[-1]
    intrinsics = torch.as_tensor(k, device="cuda", dtype=torch.float32).repeat(count, 1, 1)
    captures = torch.as_tensor(data["rgb"][:count], device="cuda").permute(0, 3, 1, 2).float() / 255
    rendered, alpha, _ = rasterization(
        cloud["means"], cloud["quats"], cloud["scales"], cloud["opacities"], cloud["colors"],
        torch.linalg.inv(poses), intrinsics, width, height, near_plane=.15, far_plane=8.,
        eps2d=.25 * (width / data["depth"].shape[-1]) ** 2, render_mode="RGB+ED",
    )
    coverage = alpha.permute(0, 3, 1, 2) >= .5
    rgb = rendered[..., :3].permute(0, 3, 1, 2).clamp(0, 1)
    depths = rendered[..., 3:].permute(0, 3, 1, 2).contiguous()
    return captures, rgb, depths, coverage, poses, intrinsics


@torch.no_grad()
def detect(data, cloud, out):
    detector = ChangeDet(None, out)
    captures, rgb, depths, coverage, poses, intrinsics = render_inputs(data, cloud)
    height, width = captures.shape[-2:]
    count = len(captures)
    move_out, changed_masks, per_view = [], [], []
    for i in range(count):
        m = coverage[i:i + 1]
        before = torch.where(m, rgb[i:i + 1], captures[i:i + 1]).contiguous()
        after = captures[i:i + 1].contiguous()
        empty = torch.empty((0, 1, height, width), device="cuda")
        reason = None
        try:
            changed, all_changed = detector.image_diff(before, after)
        except (AssertionError, cv2.error) as exc:
            changed = all_changed = empty
            reason = str(exc)
        changed_masks.append(all_changed)
        selected = empty
        if len(changed):
            masks, scores = effsam_refine_masks(before, changed, expand=0.)
            keep = [masks[j:j + 1] for j, s in enumerate(scores) if s > .95]
            if keep:
                masks = split_masks(torch.cat(keep), .01)
                masks = masks.bool() & m
                selected = masks[masks.flatten(1).any(1)].float()
        move_out.append(selected)
        per_view.append(dict(frame=int(data["indices"][i]), changed=len(changed), move_out=len(selected),
                             render_coverage=float(m.float().mean()), reason=reason))
        if len(all_changed):
            image = (all_changed.any(0).squeeze().cpu().numpy() * 255).astype(np.uint8)
            cv2.imwrite(str(out / f"change_{data['indices'][i]}.png"), image)
    largest = max(map(len, move_out))
    if largest == 0:
        return [], per_view
    source = [i for i in range(count) if len(move_out[i]) == largest]
    points, templates = detector.match_move_out(rgb[source], depths[source], [move_out[i] for i in source],
                                                poses[source], intrinsics[source], pcd_filter=.98)
    selected = [i for i in range(count) if len(changed_masks[i])]
    masks = [dilate_masks(changed_masks[i].any(dim=0, keepdim=True), 10) for i in selected]
    features = detector.get_features_in_masks(captures[selected], masks)
    return estimate(detector, data, features, selected, poses, intrinsics, points, templates), per_view


def estimate(detector, data, features, selected, poses, intrinsics, points, templates):
    height, width = data["rgb"].shape[1:3]
    candidates = []
    for xyz, template in zip(points, templates, strict=True):
        best, best_matches, best_pose = 0, 0, None
        errors = []
        for i, feature in zip(selected, features, strict=True):
            if not feature or feature[0]["keypoints"].shape[1] < 4:
                errors.append(dict(frame=int(data["indices"][i]), reason="fewer than four changed-region keypoints"))
                continue
            camera_to_old_object, inliers, matches = template.PnP(feature[0], intrinsics[i], height, width,
                                                                detector.matcher)
            errors.append(dict(frame=int(data["indices"][i]), inliers=int(inliers), matches=int(matches)))
            if camera_to_old_object is not None and inliers > best:
                best_pose = (poses[i] @ camera_to_old_object.inverse()).cpu().numpy()
                best, best_matches = int(inliers), int(matches)
        candidates.append(dict(xyz=xyz.cpu().numpy(), transform=best_pose, inliers=best,
                               matches=best_matches, views=errors))
    return candidates


@torch.no_grad()
def fixed_mask_diagnostic(source, revisit, cloud, masks, target, output):
    """Isolate the same 3DGS-CD pose solver using the frozen prompted masks."""
    detector = ChangeDet(None, output)
    source_capture, _, depth, coverage, poses, intrinsics = render_inputs(source, cloud)
    captures, _, _, _, new_poses, new_intrinsics = render_inputs(revisit, cloud)
    masks = [torch.nn.functional.interpolate(
        torch.as_tensor(value == target, device="cuda")[:, None].float(), size=captures.shape[-2:]).bool()
        for value in masks]
    source_mask = masks[0] & coverage
    source_views = torch.nonzero(source_mask.flatten(1).sum(1) >= 16).flatten().tolist()
    target_views = torch.nonzero(masks[1].flatten(1).sum(1) >= 16).flatten().tolist()
    if not source_views or not target_views:
        return []
    points, templates = detector.match_move_out(
        source_capture[source_views], depth[source_views], [source_mask[i:i + 1].float() for i in source_views],
        poses[source_views], intrinsics[source_views], pcd_filter=.98)
    features = detector.get_features_in_masks(captures[target_views], [masks[1][i:i + 1] for i in target_views])
    return estimate(detector, revisit, features, target_views, new_poses, new_intrinsics, points, templates)


def score(candidates, reference, old_asset):
    tree = cKDTree(old_asset)
    center = old_asset.mean(axis=0)
    for candidate in candidates:
        distance = tree.query(candidate.pop("xyz"))[0]
        candidate["old_asset_support_30mm"] = float((distance <= .030).mean())
        candidate["median_old_asset_distance_mm"] = float(np.median(distance) * 1000)
        transform = candidate.pop("transform")
        candidate["T"] = transform.tolist() if transform is not None else None
        if transform is not None:
            candidate["center_error_mm"] = float(1000 * np.linalg.norm(
                transform[:3, :3] @ center + transform[:3, 3] - reference[:3, :3] @ center - reference[:3, 3]))
            candidate["rotation_error_deg"] = float(Rotation.from_matrix(
                transform[:3, :3] @ reference[:3, :3].T).magnitude() * 180 / np.pi)
    if not candidates:
        return None
    index = max(range(len(candidates)), key=lambda i: candidates[i]["old_asset_support_30mm"])
    return index if candidates[index]["old_asset_support_30mm"] >= .5 else None


def main(projects, asset, output, diagnostic=False):
    start = perf_counter()
    parent = projects / "ObjectUpdate/runs/E259"
    keys = ("fit", "rgb", "K", "poses", "depth", "indices")
    with np.load(parent / "input/visit3.npz") as archive:
        data = {key: archive[key] for key in keys}
    cloud = torch.load(parent / "result-v2/gaussians.pt", weights_only=True, map_location="cuda")
    output.mkdir(parents=True, exist_ok=False)
    candidates, views = detect(data, cloud, output)
    torch.cuda.synchronize()
    fitting_time = perf_counter() - start
    names = json.loads((parent / "input/protocol.json").read_text())["names"]
    asset_id = names.index("004_sugar_box")
    reference = np.load(parent / "input/transforms.npy")[asset_id]
    with np.load(asset) as annotated:
        coordinates = annotated["xyz"]
    target = score(candidates, reference, coordinates)
    summary = dict(candidates=candidates, scored_candidate=target, views=views, fitting_s=fitting_time,
                   wall_s=perf_counter() - start)
    if diagnostic:
        start_diagnostic = perf_counter()
        with np.load(parent / "input/visit2.npz") as archive:
            source = {key: archive[key] for key in keys}
        with np.load(projects / "ObjectUpdate/runs/E260/sam2-v2/fit_masks.npz") as archive:
            masks = [archive["old"], archive["revisit"]]
        poses = fixed_mask_diagnostic(source, data, cloud, masks, asset_id, output)
        target = score(poses, reference, coordinates)
        summary["fixed_mask_diagnostic"] = dict(candidates=poses, scored_candidate=target,
                                                wall_s=perf_counter() - start_diagnostic)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("projects", "asset", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixed-mask-diagnostic", action="store_true")
    cli = parser.parse_args()
    main(cli.projects, cli.asset, cli.output, cli.fixed_mask_diagnostic)
