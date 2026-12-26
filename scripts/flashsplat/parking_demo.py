"""Fuse prompted car instances into the fixed E038 FastGS map."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from benchmark import camera, stop
from gaussian_renderer import flashsplat_render
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
from scene.gaussian_model import GaussianModel


PALETTE = np.array([[0, 0, 0], [42, 220, 190], [255, 157, 46]], dtype=np.uint8)
PIPE = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)


def predictor(args):
    deps = args.root / "GaussianGrouping/mask-deps"
    sys.path[:0] = [str(deps), str(deps / "Tracking-Anything-with-DEVA")]
    from segment_anything import SamPredictor, sam_model_registry
    if args.vit_l:
        model = sam_model_registry["vit_l"](checkpoint=str(args.vit_l))
    else:
        from deva.ext.MobileSAM.setup_mobile_sam import setup_model
        model = setup_model()
        model.load_state_dict(torch.load(
            args.root / "GaussianGrouping/mobile_sam.pt", map_location="cpu", weights_only=True))
    return SamPredictor(model.cuda().eval())


def prompt_mask(model, rgb, frame, boxes):
    model.set_image(rgb)
    # The rear car is occluded by the front car in the final close-up views.
    # Points help SAM distinguish the visible rear car from the foreground.
    rear_points = {
        "000453.png": [213, 83], "000456.png": [232, 80],
        "000462.png": [239, 96], "000465.png": [190, 83],
        "000471.png": [120, 103], "000477.png": [62, 64], "000480.png": [48, 48],
    }
    masks = []
    for instance, box in enumerate(boxes):
        point = rear_points.get(frame) if instance == 0 else None
        proposals, scores, _ = model.predict(
            box=np.asarray(box), point_coords=np.asarray([point]) if point else None,
            point_labels=np.asarray([1]) if point else None, multimask_output=True,
        )
        masks.append(proposals[np.argmax(scores)])
    labels = np.zeros(rgb.shape[:2], np.uint8)
    labels[masks[0]] = 1
    labels[masks[1]] = 2
    # Ignore the manually unprompted rear vehicle when the foreground fills the frame.
    if frame in {"000477.png", "000480.png"}:
        x0, y0, x1, y1 = boxes[0]
        region = labels[y0:y1 + 1, x0:x1 + 1]
        region[region != 2] = 3
    return labels


def vote(view, cloud, black, labels):
    return flashsplat_render(view, cloud, PIPE, black,
                            gt_mask=torch.as_tensor(labels, device="cuda"), obj_num=3)["used_count"]


def project(view, cloud, labels, color_basis, cut):
    evidence = flashsplat_render(view, cloud, PIPE, color_basis[0],
                                 override_color=color_basis[labels])["render"]
    target_mass, target = evidence[1:].max(dim=0)
    hard = torch.where(target_mass >= cut, target + 1, 0)
    return hard.cpu().numpy().astype(np.uint8)


def clean_mask(labels):
    cleaned = labels.copy()
    for instance in (1, 2):
        mask = labels == instance
        components, count = ndimage.label(mask)
        if count:
            areas = np.bincount(components.ravel())
            areas[0] = 0
            cleaned[mask & (components != areas.argmax())] = 0
    return cleaned


def refine_image(sam, rgb, projected, *, local_crop=False):
    """Optional image-space result prompted entirely by the projected instances."""
    if not local_crop:
        sam.set_image(rgb)
    candidates = []
    for instance in (1, 2):
        prior = projected == instance
        ys, xs = np.where(prior)
        if not len(xs):
            candidates.append(prior)
            continue
        height, width = prior.shape
        box = np.array([max(0, xs.min() - 9), max(0, ys.min() - 9),
                        min(width - 1, xs.max() + 9), min(height - 1, ys.max() + 9)])
        interior = ndimage.distance_transform_edt(prior)
        y, x = np.unravel_index(interior.argmax(), prior.shape)
        points, signs = [[x, y]], [1]
        other = (projected > 0) & ~prior
        if other.any():
            y, x = np.unravel_index(ndimage.distance_transform_edt(other).argmax(), prior.shape)
            points.append([x, y])
            signs.append(0)
        points = np.asarray(points)
        if local_crop:
            margin = max(24, round(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.16))
            x0, y0 = max(0, xs.min() - margin), max(0, ys.min() - margin)
            x1, y1 = min(width, xs.max() + margin + 1), min(height, ys.max() + margin + 1)
            sam.set_image(rgb[y0:y1, x0:x1].copy())
            visible = ((points >= [x0, y0]) & (points < [x1, y1])).all(1)
            points = points[visible] - [x0, y0]
            signs = np.asarray(signs)[visible]
            box -= [x0, y0, x0, y0]
        proposals, quality, _ = sam.predict(
            box=box, point_coords=points, point_labels=np.asarray(signs),
            multimask_output=True,
        )
        if local_crop:
            full = np.zeros((len(proposals), height, width), dtype=bool)
            full[:, y0:y1, x0:x1] = proposals
            proposals = full
        agreement = (proposals & prior).sum((1, 2)) / (proposals | prior).sum((1, 2))
        best = (0.7 * agreement + 0.3 * quality).argmax()
        candidates.append(proposals[best] if agreement[best] >= 0.70 else prior)
    labels = projected.copy()
    first, second = candidates
    labels[~first & ~second] = 0
    labels[first & ~second] = 1
    labels[second & ~first] = 2
    return clean_mask(labels)


def overlay(rgb, labels):
    image = rgb.copy()
    selected = (labels == 1) | (labels == 2)
    image[selected] = (rgb[selected] * 0.52 + PALETTE[labels[selected]] * 0.48).astype(np.uint8)
    return image


def save_image(path, data):
    Image.fromarray(data).save(path)


@torch.inference_mode()
def main(args):
    split = args.root / "datasets/mid360/E038"
    train = set((split / "train.txt").read_text().splitlines())
    test = set((split / "test.txt").read_text().splitlines())
    setup = json.loads(args.prompts.read_text())
    if not (set(setup["fit"]) | set(setup["dev"]) <= train and set(setup["test"]) <= test
            and not set(setup["fit"]) & set(setup["dev"])):
        raise ValueError("Invalid semantic split")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    transforms = split / "sparse/0"
    intr = read_intrinsics_binary(str(transforms / "cameras.bin"))
    records = {record.name: record for record in read_extrinsics_binary(
        str(transforms / "images.bin")).values()}
    names = list(setup["fit"]) + setup["dev"] + setup["test"]
    views = {name: camera(records[name], intr[records[name].camera_id]) for name in names}
    model_path = args.root / "FastGS/runs/E038/point_cloud/iteration_30000/point_cloud.ply"
    scene = GaussianModel(3)
    scene.load_ply(str(model_path))
    count = len(scene.get_xyz)
    if count != 205635:
        raise ValueError(f"Unexpected Gaussian count in E038: {count}")
    old = torch.as_tensor(np.load(args.root / "FlashSplat/runs/E049/labels.npy"),
                          device="cuda", dtype=torch.long)
    if old.shape != (count,):
        raise ValueError("E049 labels do not match E038")
    basis = torch.eye(3, device="cuda")
    black = torch.zeros(3, device="cuda")
    start = perf_counter()
    sam = predictor(args)
    sam_load = stop(start)
    start = perf_counter()
    masks = {}
    for name, boxes in setup["fit"].items():
        rgb = np.asarray(Image.open(split / "images" / name).convert("RGB"))
        mask = prompt_mask(sam, rgb, name, boxes)
        masks[name] = mask
        save_image(out / f"fit_{name}", overlay(rgb, mask))
    sam_seconds = stop(start)
    start = perf_counter()
    votes = torch.zeros((3, count), device="cuda")
    agreement = torch.zeros((2, count), device="cuda", dtype=torch.int16)
    for name, mask in masks.items():
        evidence = vote(views[name], scene, black, mask)[:3]
        votes += evidence
        total = evidence.sum(0)
        agreement += (evidence[1:] > 0.55 * total) & (total >= 0.03)
    total = votes.sum(0)
    strength, winner = votes[1:].max(0)
    view_support = agreement.gather(0, winner[None]).squeeze(0)
    labels = torch.where((strength > args.vote_min * total) & (view_support >= 2), winner + 1, 0)
    baseline = torch.zeros_like(labels)
    id_map = {}
    for group in old.unique().tolist():
        if group > 0:
            selection = old == group
            group_weight = votes[:, selection].sum(1)
            mass, instance = group_weight[1:].max(0)
            if mass > 0.5 * group_weight.sum():
                baseline[selection] = instance + 1
                id_map[group] = int(instance) + 1
    fuse_seconds = stop(start)
    np.save(out / "labels.npy", labels.cpu().numpy().astype(np.uint8))
    start = perf_counter()
    refine_seconds = 0.0
    for name in setup["dev"] + setup["test"]:
        rgb = np.asarray(Image.open(split / "images" / name).convert("RGB"))
        save_image(out / f"rgb_{name}", rgb)
        for stage, label in (("baseline", baseline), ("result", labels)):
            rendered = project(views[name], scene, label, basis, args.cut)
            if stage == "result":
                rendered = clean_mask(rendered)
            save_image(out / f"{stage}_id_{name}", rendered)
            save_image(out / f"{stage}_{name}", overlay(rgb, rendered))
        if args.refine_image:
            refine_start = perf_counter()
            refined = refine_image(sam, rgb, rendered)
            refine_seconds += stop(refine_start)
            save_image(out / f"refined_id_{name}", refined)
            save_image(out / f"refined_{name}", overlay(rgb, refined))
        if name in setup["test"]:
            rgb_render = flashsplat_render(views[name], scene, PIPE, black)["render"]
            rgb_render = (255 * rgb_render.permute(1, 2, 0).cpu().numpy().clip(0, 1)).astype(np.uint8)
            save_image(out / f"map_{name}", rgb_render)
            save_image(out / f"map_labels_{name}", overlay(rgb_render, rendered))
            save_image(out / f"mask_{name}", PALETTE[rendered])
            for instance in (1, 2):
                mask = (rendered == instance).astype(np.uint8) * instance
                save_image(out / f"car{instance}_{name}", overlay(rgb, mask))
                visible_car = rgb_render.copy()
                visible_car[mask == 0] = 0
                save_image(out / f"isolated{instance}_{name}", visible_car)
    report = dict(
        gpu=torch.cuda.get_device_name(), model="SAM ViT-L" if args.vit_l else "MobileSAM",
        fit=list(setup["fit"]), dev=setup["dev"], test=setup["test"], gaussians=count,
        labeled=torch.bincount(labels, minlength=3).tolist(), baseline_id_map=id_map,
        sam_load_seconds=sam_load, prompt_seconds=sam_seconds, fuse_seconds=fuse_seconds,
        export_seconds=stop(start), image_refine_seconds=refine_seconds,
        image_refine=args.refine_image, vote_min=args.vote_min, opacity_min=args.cut,
    )
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.home() / "remotecode-bit")
    parser.add_argument("--vit-l", type=Path)
    parser.add_argument("--vote-min", type=float, default=0.50)
    parser.add_argument("--cut", type=float, default=0.48)
    parser.add_argument("--refine-image", action="store_true")
    main(parser.parse_args())
