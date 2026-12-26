"""Fit per-Gaussian class probabilities using fixed FastGS geometry."""
import argparse
import json
from math import tan
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from diff_gaussian_rasterization import GaussianRasterizer, GaussianRasterizationSettings
from parking_demo import (
    PALETTE, PIPE, GaussianModel, camera, clean_mask, flashsplat_render, overlay,
    predictor, project, prompt_mask, read_extrinsics_binary, read_intrinsics_binary,
    refine_image, save_image, stop, vote,
)


def rasterizer(view, background):
    return GaussianRasterizer(GaussianRasterizationSettings(
        image_height=view.image_height, image_width=view.image_width,
        tanfovx=tan(view.FoVx / 2), tanfovy=tan(view.FoVy / 2),
        bg=background, scale_modifier=1.0,
        viewmatrix=view.world_view_transform, projmatrix=view.full_proj_transform,
        sh_degree=0, campos=view.camera_center, prefiltered=False, debug=False,
    ))


def image_for(split, name):
    with Image.open(split / "images" / name) as image:
        return np.asarray(image.convert("RGB"))


@torch.no_grad()
def supervision(split, setup, scene, views, previous, names, sam, basis, black, local_crop):
    masks, weights = [], []
    votes = torch.zeros((3, len(previous)), device="cuda")
    for name in names:
        rgb = image_for(split, name)
        if name in setup["fit"]:
            mask = prompt_mask(sam, rgb, name, setup["fit"][name])
        else:
            initial = clean_mask(project(views[name], scene, previous, basis, 0.48))
            mask = refine_image(sam, rgb, initial, local_crop=local_crop)
        votes += vote(views[name], scene, black, mask)[:3]
        edge = np.zeros(mask.shape, dtype=bool)
        for instance in (1, 2):
            obj = mask == instance
            edge |= ndimage.binary_dilation(obj, iterations=4) ^ ndimage.binary_erosion(obj, iterations=4)
        weight = np.where(edge, 4.0, np.where(mask > 0, 2.0, 1.0))
        weight[mask == 3] = 0
        weights.append(torch.as_tensor(weight, device="cuda", dtype=torch.float32))
        masks.append(torch.as_tensor(mask.clip(0, 2), device="cuda", dtype=torch.long))
    return votes, masks, weights


def optimize(scene, rasters, masks, weights, votes, previous, steps, basis):
    start = perf_counter()
    count = len(previous)
    mask_count = len(masks)
    total = votes.sum(0)
    candidate = (previous > 0) | (votes[1:].max(0).values > 0.04 + 0.08 * total)
    if not candidate.any():
        raise RuntimeError("No candidate Gaussians match the vehicles")
    location = torch.nonzero(candidate).flatten()
    initial = votes[:, candidate].T
    initial = initial / initial.sum(1, keepdim=True).clamp_min(0.0001)
    initial = (0.67 * initial + 0.33 * basis[previous[candidate]]).clamp_min(0.02)
    logits = torch.nn.Parameter(initial.log())
    solver = torch.optim.Adam([logits], lr=0.12, fused=True)
    defaults = basis[0].expand(count, -1)
    xyz = scene.get_xyz.detach()
    mean_2d = torch.zeros_like(xyz)
    geometry = dict(means3D=xyz, means2D=mean_2d, opacities=scene.get_opacity.detach(),
                    scales=scene.get_scaling.detach(), rotations=scene.get_rotation.detach())
    history = []
    rng = np.random.default_rng(51)
    for step in range(steps):
        if step % mask_count == 0:
            order = rng.permutation(mask_count)
        index = order[step % mask_count]
        solver.zero_grad(set_to_none=True)
        probability = torch.softmax(logits, dim=1)
        colors = defaults.index_copy(0, location, probability)
        projected = rasters[index](colors_precomp=colors, **geometry)[0]
        target = projected.gather(0, masks[index][None]).squeeze(0)
        cross_entropy = (-target.clamp_min(1e-5).log() * weights[index]).mean()
        regularization = 0.008 * (probability - initial).square().mean()
        loss = cross_entropy + regularization
        loss.backward()
        solver.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            history.append((step + 1, float(loss.detach())))
    with torch.no_grad():
        probabilities = defaults.index_copy(0, location, torch.softmax(logits, dim=1))
    return probabilities, history, len(location), stop(start)


@torch.no_grad()
def export(args, split, setup, scene, views, probabilities, sam, black, previous_dir):
    out = args.output
    refine_seconds = 0.0
    background = torch.tensor([1.0, 0.0, 0.0], device="cuda")
    for name in setup["dev"] + setup["test"]:
        rgb = image_for(split, name)
        scores = flashsplat_render(views[name], scene, PIPE, background,
                                   override_color=probabilities)["render"]
        mass, instance = scores[1:].max(dim=0)
        threshold = mass.new_tensor(args.cut)
        if threshold.ndim:
            threshold = threshold[instance]
        mask = clean_mask(torch.where(mass >= threshold, instance + 1, 0).cpu().numpy().astype(np.uint8))
        save_image(out / f"result_id_{name}", mask)
        save_image(out / f"result_{name}", overlay(rgb, mask))
        if name in setup["test"]:
            for prev_stage, new_stage in (("baseline", "baseline"), ("result", "prev3d"),
                                           ("refined", "prevrefined"), ("rgb", "rgb"), ("map", "map")):
                (out / f"{new_stage}_{name}").write_bytes((previous_dir / f"{prev_stage}_{name}").read_bytes())
                if prev_stage in {"result", "refined", "baseline"}:
                    (out / f"{new_stage}_id_{name}").write_bytes(
                        (previous_dir / f"{prev_stage}_id_{name}").read_bytes())
            start = perf_counter()
            refined = refine_image(sam, rgb, mask, local_crop=args.crop_refine)
            refine_seconds += stop(start)
            save_image(out / f"refined_id_{name}", refined)
            save_image(out / f"refined_{name}", overlay(rgb, refined))
            save_image(out / f"mask_{name}", PALETTE[mask])
            rgb_map = np.asarray(Image.open(out / f"map_{name}").convert("RGB"))
            save_image(out / f"map_labels_{name}", overlay(rgb_map, mask))
            for instance in (1, 2):
                isolated = np.where((mask == instance)[..., None], rgb_map, 0)
                save_image(out / f"isolated{instance}_{name}", isolated)
    return refine_seconds


def run(args):
    begin = perf_counter()
    split = args.root / "datasets/mid360/E038"
    setup = json.loads(args.prompts.read_text())
    training_split = (split / "train.txt").read_text().splitlines()
    test_split = (split / "test.txt").read_text().splitlines()
    excluded = set(setup["dev"]) | set(test_split)
    anchors = set(setup["fit"])
    if not anchors <= set(training_split) or excluded & anchors or not set(setup["test"]) <= set(test_split):
        raise ValueError("Invalid train, development and test splits")
    names = [name for name in training_split if 388 <= int(Path(name).stem) <= 480 and name not in excluded]
    model = split / "sparse/0"
    intr = read_intrinsics_binary(str(model / "cameras.bin"))
    records = {row.name: row for row in read_extrinsics_binary(str(model / "images.bin")).values()}
    views = {name: camera(records[name], intr[records[name].camera_id])
             for name in names + setup["dev"] + setup["test"]}
    cloud = GaussianModel(3)
    cloud.load_ply(str(args.root / "FastGS/runs/E038/point_cloud/iteration_30000/point_cloud.ply"))
    previous_dir = args.previous
    previous = torch.as_tensor(np.load(previous_dir / "labels.npy"), dtype=torch.long, device="cuda")
    if len(cloud.get_xyz) != 205635 or previous.shape != (len(cloud.get_xyz),):
        raise ValueError("Map and E050 label ordering do not match")
    args.output.mkdir(parents=True, exist_ok=False)
    basis = torch.eye(3, device="cuda")
    black = torch.zeros(3, device="cuda")
    start = perf_counter()
    sam = predictor(args)
    model_load_seconds = stop(start)
    start = perf_counter()
    votes, masks, weights = supervision(
        split, setup, cloud, views, previous, names, sam, basis, black, args.local_crop)
    supervision_seconds = stop(start)
    rasters = [rasterizer(views[name], basis[0]) for name in names]
    probability, history, candidates, optimization_seconds = optimize(
        cloud, rasters, masks, weights, votes, previous, args.steps, basis)
    np.save(args.output / "probabilities.npy", probability.cpu().numpy())
    np.save(args.output / "labels.npy", probability.argmax(1).cpu().numpy().astype(np.uint8))
    start = perf_counter()
    refine_seconds = export(args, split, setup, cloud, views, probability, sam, black, previous_dir)
    export_seconds = stop(start)
    report = dict(
        gpu=torch.cuda.get_device_name(), model="SAM ViT-L" if args.vit_l else "MobileSAM",
        fit=names, box_views=sorted(anchors), dev=setup["dev"], test=setup["test"],
        gaussians=len(previous), candidate_gaussians=candidates,
        labeled=torch.bincount(probability.argmax(1), minlength=3).tolist(),
        model_load_seconds=model_load_seconds, supervision_seconds=supervision_seconds,
        steps=args.steps, losses=history, optimization_seconds=optimization_seconds,
        image_refine=True, local_crop=args.local_crop, crop_refine=args.crop_refine,
        image_refine_seconds=refine_seconds, export_seconds=export_seconds,
        opacity_min=args.cut, wall_inside_python=stop(begin),
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.home() / "remotecode-bit")
    parser.add_argument("--vit-l", type=Path)
    parser.add_argument("--local-crop", action="store_true")
    parser.add_argument("--crop-refine", action="store_true")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--cut", type=float, default=0.48)
    run(parser.parse_args())
