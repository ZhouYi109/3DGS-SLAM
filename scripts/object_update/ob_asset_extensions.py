"""Measure official asset extraction and pruning modules on the E261 replay."""

import argparse
import importlib.util
from importlib.machinery import ModuleSpec
import json
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace
import sys

import cv2
import numpy as np
import torch
from torch import nn

from ob_cob_baseline import evaluate
from ob_semantic_baselines import grouping_camera
from run_ob_baselines import sync


def cloud_model(cloud, model):
    model._xyz = nn.Parameter(cloud["means"].clone())
    model._features_dc = nn.Parameter(((cloud["colors"] - .5) / .28209479177387814)[:, None, :])
    model._features_rest = nn.Parameter(cloud["colors"].new_empty((len(model._xyz), 0, 3)))
    model._scaling = nn.Parameter(cloud["scales"].log())
    model._rotation = nn.Parameter(cloud["quats"].clone())
    model._opacity = nn.Parameter(torch.logit(cloud["opacities"][:, None].clamp(1e-6, 1 - 1e-6)))
    return model


def clean_gs(cloud, source, masks, output, official):
    from plyfile import PlyData, PlyElement

    spec = importlib.util.spec_from_file_location("clean_gs_stock", official)
    stock = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stock
    spec.loader.exec_module(stock)
    start = perf_counter()
    masks_dir = output / "masked_images"
    masks_dir.mkdir()
    vertices = np.empty(len(cloud["means"]), dtype=[(key, "<f4") for key in (
        "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
        "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")]+[("source_id", "<i4")])
    for keys, values in (
        (("x", "y", "z"), cloud["means"]),
        (("f_dc_0", "f_dc_1", "f_dc_2"), (cloud["colors"] - .5) / .28209479177387814),
        (("opacity",), torch.logit(cloud["opacities"][:, None].clamp(1e-6, 1 - 1e-6))),
        (("scale_0", "scale_1", "scale_2"), cloud["scales"].log()),
        (("rot_0", "rot_1", "rot_2", "rot_3"), cloud["quats"]),
    ):
        for key, values_column in zip(keys, values.cpu().numpy().T, strict=True):
            vertices[key] = values_column
    vertices["source_id"] = np.arange(len(vertices))
    original = output / "input.ply"
    PlyData([PlyElement.describe(vertices, "vertex")]).write(original)
    cameras = []
    for i, mask in enumerate(masks):
        name = f"{i:04}.png"
        source_rgb = source["rgb"][i, ::4, ::4]
        rgb = np.where(mask[..., None], source_rgb, 0)
        cv2.imwrite(str(masks_dir / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        height, width = mask.shape
        pose = source["poses"][i]
        cameras.append(dict(image_name=name, width=width, height=height, R=pose[:3, :3].tolist(),
                            T=pose[:3, 3].tolist(), K=source["K"].tolist()))
    cameras_path = output / "cameras.json"
    cameras_path.write_text(json.dumps(cameras))
    prepared = perf_counter()
    asset = output / "asset.ply"
    stock.clean_gs(original, cameras_path, masks_dir, asset, outlier_mode="combined",
                   color_threshold=.40, min_views=2, num_workers=6)
    finished = perf_counter()
    labels = np.zeros(len(vertices), dtype=bool)
    labels[PlyData.read(asset)["vertex"]["source_id"]] = True
    return cloud, labels, dict(preparation_s=prepared-start, processing_s=finished-prepared,
                               asset_bytes=asset.stat().st_size, input_ply_bytes=original.stat().st_size)


def light_gaussian(cloud, source, masks, labels, keep):
    from prune import calculate_v_imp_score, prune_list
    from scene.gaussian_model import GaussianModel

    start = perf_counter()
    model = cloud_model(cloud, GaussianModel(0))
    cameras = [grouping_camera(source, i) for i in range(len(masks))]
    scene = SimpleNamespace(getTrainCameras=lambda: cameras)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    with torch.no_grad():
        _, contributions = prune_list(model, scene, pipe, torch.zeros(3, device="cuda"))
        importance = calculate_v_imp_score(model, contributions, v_pow=.1)
        assert bool(torch.isfinite(importance).all())
        kept = importance.argsort(descending=True, stable=True)[:keep].sort().values
    return {key: value[kept] for key, value in cloud.items()}, labels[kept.cpu().numpy()], dict(
        processing_s=sync(start), input_gaussians=len(labels), requested_gaussians=keep,
        tied_at_cutoff=int((importance == importance[kept].min()).sum()), scope="official global-significance pruning")


def trace_3d(cloud, source, masks):
    from arguments import OptimizationParams
    from remove_ab_gaus import get_weights, split_mask
    from scene.gaussian_model import GaussianModel

    start = perf_counter()
    torch.manual_seed(265)
    # Use a right-handed tangent frame for each ellipsoid, preserving its two largest radii.
    from scipy.spatial.transform import Rotation
    order = cloud["scales"].argsort(dim=1, descending=True, stable=True)
    transforms = Rotation.from_quat(cloud["quats"].cpu().numpy()[:, [1, 2, 3, 0]]).as_matrix()
    tangents = np.take_along_axis(transforms, order.cpu().numpy()[:, None, :], axis=2)
    tangents[:, :, 2] = np.cross(tangents[:, :, 0], tangents[:, :, 1])
    quats = Rotation.from_matrix(tangents).as_quat()[:, [3, 0, 1, 2]]
    plane = dict(cloud, scales=cloud["scales"].gather(1, order[:, :2]), quats=cloud["quats"].new_tensor(quats))
    model = cloud_model(plane, GaussianModel(0))
    parser = argparse.ArgumentParser()
    options = OptimizationParams(parser).extract(parser.parse_args([]))
    model.spatial_lr_scale = 1.0
    model.training_setup(options)
    cameras = [grouping_camera(source, i) for i in range(len(masks)) if masks[i].any()]
    for camera, mask in zip(cameras, masks[masks.any(axis=(1, 2))], strict=True):
        camera.sam_mask = mask.astype(np.int16)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    background = torch.zeros(3, device="cuda")
    ready = perf_counter()
    with torch.no_grad():
        ambiguous = split_mask(model, cameras, pipe, background, threshold=25, sp_th=.4, soft_th=.8)
        split_count = int(ambiguous.sum())
        if split_count:
            model.weights_split(ambiguous, options.opacity_cull, scale=.8)
        ambiguous = split_mask(model, cameras, pipe, background, threshold=25, sp_th=.4, soft_th=.8)
        prune_count = int(ambiguous.sum())
        if prune_count:
            model.weights_prune(ambiguous, 0, -1)
        votes = get_weights(model, cameras, pipe, background)
        labels = ((votes == 1).sum(1) > (votes == 0).sum(1)).cpu().numpy()
        result = dict(means=model.get_xyz.detach(), colors=(model.get_features[:, 0] * .28209479177387814 + .5).clamp(0, 1),
                      opacities=model.get_opacity[:, 0], scales=torch.cat((model.get_scaling, model.get_scaling.min(1, keepdim=True).values * .02), dim=1),
                      quats=model.get_rotation)
    planar_control = dict(plane, scales=torch.cat((plane["scales"], plane["scales"].min(1, keepdim=True).values*.02), dim=1))
    return result, labels, planar_control, dict(preparation_s=ready-start, processing_s=sync(ready), split=split_count,
                                               pruned=prune_count, valid_mask_views=len(cameras),
                                               scope="GIT vote, split and prune on projected 2DGS; 3DGS replay uses thin normal scale")


def main(args):
    from lpipsPyTorch import LPIPS

    start = perf_counter()
    parent = args.projects / "ObjectUpdate/runs/E259"
    sam = args.projects / "ObjectUpdate/runs/E260/sam2-v2"
    visits = [dict(np.load(parent / "input" / f"visit{i}.npz")) for i in (2, 3)]
    names = json.loads((parent / "input/protocol.json").read_text())["names"]
    target = names.index("004_sugar_box")
    motion = np.stack((np.eye(4), np.load(parent / "result-v2/motions.npz")["rgbd"][target]))
    old_points = np.load(args.projects / "COB-GS/Kitchen-scene2-0-004_sugar_box.npz")["xyz"]
    with np.load(sam / "fit_masks.npz") as fit:
        masks = fit["old"] == target
    labels = np.load(sam / "labels.npy") == target
    for visit in visits:
        visit["static_bg"] = visit["truth"] == 0
        visit["truth"] = (visit["truth"] == target).astype(np.uint8)
    cloud = torch.load(parent / "result-v2/gaussians.pt", weights_only=True, map_location="cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    imports = {"light": "LightGaussian", "trace": "Trace3D"}
    if args.method in imports:
        upstream = args.projects / imports[args.method] / "upstream"
        sys.path.insert(0, str(upstream))
        if args.method == "trace":
            # Upstream's __init__ filename has a space, so its renderer is a namespace.
            pkg = ModuleType("gaussian_renderer")
            pkg.__path__ = [str(upstream / "gaussian_renderer")]
            pkg.__spec__ = ModuleSpec(pkg.__name__, loader=None, is_package=True)
            sys.modules[pkg.__name__] = pkg
    match args.method:
        case "clean":
            splats, chosen, meta = clean_gs(cloud, visits[0], masks, args.output, args.projects / "Clean-GS/preprint/clean-gs.py")
        case "light":
            splats, chosen, meta = light_gaussian(cloud, visits[0], masks, labels, args.keep)
        case "trace":
            splats, chosen, planar_control, meta = trace_3d(cloud, visits[0], masks)
    start_eval = perf_counter()
    lpips = LPIPS(net_type="vgg").cuda().eval()
    with torch.no_grad():
        metrics, phases, hits = evaluate(args.output, splats, chosen.astype(np.int64), visits, motion, old_points, lpips)
        base_dir = args.output / "unmodified"
        base_dir.mkdir()
        _, _, base_hits = evaluate(base_dir, cloud, labels.astype(np.int64), visits, motion, old_points, lpips)
        if args.method == "trace":
            planar_dir = args.output / "planar_flash_control"
            planar_dir.mkdir()
            control, _, control_hits = evaluate(planar_dir, planar_control, labels.astype(np.int64), visits,
                                                motion, old_points, lpips)
            meta["planar_flash_control"] = dict(metrics=control, trace_only=int((hits & ~control_hits).sum()),
                                                planar_only=int((control_hits & ~hits).sum()))
    np.savez_compressed(args.output / "paired_background.npz", method=hits, flash=base_hits)
    meta.update(metrics=metrics, eval_s=phases, wall_s=sync(start), evaluation_wall_s=sync(start_eval),
                frames_fit=[int(v["fit"]) for v in visits], frames_test=[len(v["depth"])-int(v["fit"]) for v in visits],
                object_gaussians=int(chosen.sum()), method=args.method,
                method_only_hit=int((hits & ~base_hits).sum()), flash_only_hit=int((base_hits & ~hits).sum()))
    (args.output / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "metrics"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("clean", "light", "trace"))
    parser.add_argument("projects", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep", type=int, default=46388)
    main(parser.parse_args())
