"""Run the official COB-GS boundary updates on the frozen E260 sugar-box replay."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch import nn

from ob_rigid_baselines import point_raster, score
from ob_semantic_baselines import grouping_camera
from run_ob_baselines import gaussian_raster, gpu, publish_views, rgb_scores, sync, transform_cloud


def fit_cob(cloud, source, masks, passes):
    from arguments import OptimizationParams, PipelineParams
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from utils.loss_utils import l1_loss, ssim
    from utils.sh_utils import RGB2SH

    parser = argparse.ArgumentParser()
    opt_group, pipe_group = OptimizationParams(parser), PipelineParams(parser)
    defaults = parser.parse_args([])
    opt, pipe = opt_group.extract(defaults), pipe_group.extract(defaults)
    if passes < 2 or passes % 4 != 2:
        raise ValueError("COB-GS passes must end after a two-pass mask phase")
    opt.include_mask = True
    model = GaussianModel(sh_degree=0)
    model._xyz = nn.Parameter(cloud["means"].clone())
    model._features_dc = nn.Parameter(RGB2SH(cloud["colors"]).unsqueeze(1))
    model._features_rest = nn.Parameter(cloud["colors"].new_empty((len(model._xyz), 0, 3)))
    model._scaling = nn.Parameter(cloud["scales"].log())
    model._rotation = nn.Parameter(cloud["quats"].clone())
    model._opacity = nn.Parameter(torch.logit(cloud["opacities"][:, None].clamp(1e-6, 1 - 1e-6)))
    centers = source["poses"][:len(masks), :3, 3]
    extent = 1.1 * np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()
    model.spatial_lr_scale = float(extent)
    model._exposure = nn.Parameter(torch.eye(3, 4, device="cuda").repeat(len(masks), 1, 1))
    model.training_setup(opt)

    cameras = [grouping_camera(source, i) for i in range(len(masks))]
    targets = gpu(source["rgb"][:len(masks), ::4, ::4]).permute(0, 3, 1, 2) / 255
    backgrounds = gpu([0, 0, 0])
    masks = gpu(masks, torch.float32)
    rng = np.random.default_rng(261)
    torch.manual_seed(261)
    history = []
    for epoch in range(passes):
        mask_training = epoch % 4 < 2
        model.add_training_state(mask_training)
        opt.include_mask = mask_training
        for index in rng.permutation(len(cameras)):
            image = render(cameras[index], model, pipe, backgrounds, opt)
            if mask_training:
                target = masks[index]
                loss = ((1 - target) * image["mask"] - target * image["mask"]).mean()
                loss.backward()
                with torch.no_grad():
                    model.add_mask_signal_densification_stats(image["mask_signals"])
                model.mask_optimizer.step()
                model.mask_optimizer.zero_grad(set_to_none=True)
            else:
                rgb, target = image["render"], targets[index]
                loss = (1 - opt.lambda_dssim) * l1_loss(rgb, target)
                loss = loss + opt.lambda_dssim * (1 - ssim(rgb, target))
                loss.backward()
                model.optimizer.step()
                model.optimizer.zero_grad(set_to_none=True)
        if epoch % 4 == 1:
            before = len(model._xyz)
            with torch.no_grad():
                model.mask_and_split(opt.mask_signals_threshold, extent, 2 * len(cameras),
                                     prune_only=epoch == passes - 1)
            history.append({"pass": epoch + 1, "before": before, "after": len(model._xyz)})
    with torch.no_grad():
        result = dict(means=model.get_xyz.detach(), colors=(model.get_features_dc[:, 0] * .28209479177387814 + .5).clamp(0, 1),
                      opacities=model.get_opacity[:, 0], scales=model.get_scaling, quats=model.get_rotation)
        return result, model.get_mask.detach().cpu().numpy() > .90, history


def boundary_counts(pred, truth, valid):
    kernel = np.ones((3, 3), np.uint8)
    inner = cv2.erode(valid.astype("uint8"), kernel).astype(bool)
    edges = [m & ~cv2.erode(m.astype("uint8"), kernel).astype(bool) & inner for m in (pred, truth)]
    pd, gt = edges
    return np.array([(pd & cv2.dilate(gt.astype("uint8"), kernel).astype(bool)).sum(), pd.sum(),
                     (gt & cv2.dilate(pd.astype("uint8"), kernel).astype(bool)).sum(), gt.sum()])


def evaluate(output, cloud, labels, visits, motion, old_points, perceptual):
    source, revisit = visits
    phases, timing = {}, {}
    background_hits = []
    colors = np.array([[30, 30, 30], [235, 94, 38]], dtype=np.uint8)
    for phase, data in (("source", source), ("revisit", revisit)):
        start = perf_counter()
        moved, ids = (cloud, labels) if phase == "source" else transform_cloud(cloud, labels, motion)
        samples = []
        boundary = np.zeros(4, dtype=int)
        background = np.zeros(6, dtype=int)
        per_view = {}
        bg_error_sum = 0.
        for i in range(int(data["fit"]), len(data["depth"])):
            prediction = gaussian_raster(moved, ids, data, i, 2)
            samples.append((i, prediction))
            _, depth, pred = prediction
            real, truth = data["depth"][i], data["truth"][i]
            valid = np.isfinite(real)
            b = boundary_counts(pred == 1, truth == 1, valid)
            boundary += b
            if phase == "revisit":
                _, unmoved, _ = gaussian_raster(cloud, labels, data, i, 2)
                _, footprint, _ = point_raster(old_points, np.zeros_like(old_points),
                                               np.ones(len(old_points)), data, i)
                footprint = cv2.erode(footprint.astype("float32"), np.ones((3, 3), np.uint8))
                bg = valid & data["static_bg"][i]
                old_exposed = bg & (footprint + .015 < real)
                residual = old_exposed & (depth + .015 < real)
                before_ok = bg & (np.abs(unmoved - np.where(valid, real, 0)) <= .015)
                covered = bg & np.isfinite(depth)
                ok = covered & (np.abs(depth - np.where(valid, real, 0)) <= .015)
                background_hits.append(ok)
                counts = [bg.sum(), covered.sum(), ok.sum(), (before_ok & ~ok).sum(),
                          old_exposed.sum(), residual.sum()]
                background += counts
                bg_error_sum += np.abs(depth[covered] - real[covered]).sum()
                per_view[str(data["indices"][i])] = [int(value) for value in counts]
        result = score(samples, data, [1]) | rgb_scores(samples, data, perceptual)
        result["boundary_f1_1px"] = (float(2 * boundary[0] * boundary[2] /
                                             (boundary[0] * boundary[3] + boundary[2] * boundary[1]))
                                      if boundary[0] and boundary[2] else 0.)
        result["boundary_counts"] = boundary.tolist()
        result["primitives"] = len(ids)
        if phase == "revisit":
            names = ("background_rays", "background_covered", "background_hit_15mm",
                     "background_new_bad_rays", "old_exposed_rays", "old_residual_rays")
            result.update(dict(zip(names, background.tolist(), strict=True)))
            result["background_mae_mm"] = float(1000 * bg_error_sum / background[1]) if background[1] else None
            result["background_per_view"] = per_view
        phases[phase] = result
        timing[phase] = sync(start)
        publish_views(output, phase, samples, data, colors)
    return phases, timing, np.stack(background_hits)


def main(args):
    from lpipsPyTorch import LPIPS

    start = perf_counter()
    parent = args.projects / "ObjectUpdate/runs/E259"
    sam = args.projects / "ObjectUpdate/runs/E260/sam2-v2"
    visits = [dict(np.load(parent / "input" / f"visit{i}.npz")) for i in (2, 3)]
    names = json.loads((parent / "input/protocol.json").read_text())["names"]
    target = names.index("004_sugar_box")
    motion = np.stack((np.eye(4), np.load(parent / "result-v2/motions.npz")["rgbd"][target]))
    old_points = np.load(args.asset)["xyz"]
    with np.load(sam / "fit_masks.npz") as fit:
        masks = fit["old"] == target
    for data in visits:
        data["static_bg"] = data["truth"] == 0
        data["truth"] = (data["truth"] == target).astype(np.uint8)
    cloud = torch.load(parent / "result-v2/gaussians.pt", weights_only=True, map_location="cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    lpips = LPIPS(net_type="vgg").cuda().eval()
    comparison, hits = {}, {}
    t = perf_counter()
    fitted, cob_labels, history = fit_cob(cloud, visits[0], masks, args.passes)
    train = sync(t)
    for name, splats, labels in (
        ("sam2_flashsplat", cloud, np.load(sam / "labels.npy") == target),
        ("cob_gs", fitted, cob_labels),
    ):
        t = perf_counter()
        folder = args.output / name
        folder.mkdir()
        with torch.no_grad():
            metrics, times, hits[name] = evaluate(folder, splats, labels.astype(np.int64), visits,
                                                 motion, old_points, lpips)
        comparison[name] = dict(metrics=metrics, evaluation_s=times, wall_s=sync(t),
                                object_gaussians=int(labels.sum()))
    flash, cob = hits["sam2_flashsplat"], hits["cob_gs"]
    paired = dict(cob_only_hit=int((cob & ~flash).sum()), flash_only_hit=int((flash & ~cob).sum()))
    report = dict(results=comparison, pairs=paired, density_history=history, optimization_s=train, wall_s=sync(start),
                  frame_ids=[v["indices"].tolist() for v in visits], passes=args.passes, target=names[target])
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--passes", type=int, default=14)
    main(parser.parse_args())
