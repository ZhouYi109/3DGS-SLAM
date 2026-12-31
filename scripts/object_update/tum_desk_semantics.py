"""Evaluate Gaussian semantic features on frozen TUM fr1/desk geometry."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from score_tum_rgbd import load_cloud
from tum_semantic_demo import elapsed, models, open_rgb, prompt_masks, raster, sam_predictor


DISPLAY = ("000144.png", "000184.png")


def fit_saga(projects, data, cloud, k, views, train, steps):
    from ob_saga_affinity import fit_saga as optimize

    prompts = json.loads((projects / "FlashSplat/tum_desk_prompts.json").read_text())
    names = list(prompts["frames"])
    if not set(names) <= set(train):
        raise ValueError("SAGA prompts must come from the training split")
    sam = sam_predictor(projects)
    masks, depth, poses = [], [], []
    for name in names:
        capture = open_rgb(data / "images" / name)
        mask = np.zeros(capture.shape[:2], dtype=np.uint8)
        for label, foreground in prompt_masks(sam, capture, prompts["frames"][name]).items():
            mask[foreground] = label
        masks.append(mask[::4, ::4])
        with Image.open(data / "anchor_depth" / name) as image:
            metric = np.asarray(image, dtype=np.float32)[::4, ::4] / 5000.
        depth.append(np.where((metric >= .4) & (metric <= 5.), metric, np.inf))
        poses.append(np.linalg.inv(views[name][0].cpu().numpy()))
    del sam
    intrinsics = k[0].cpu().numpy().copy()
    intrinsics[:2] /= 4
    packed = dict(depth=np.stack(depth), K=intrinsics, poses=np.stack(poses))
    geom = {key: value.detach() for key, value in cloud.items()}
    choice, details = optimize(geom, packed, masks, classes=5, steps=steps)
    selected = torch.as_tensor(choice == 3, device="cuda", dtype=torch.float32)
    return selected, names, details


def emit_output(folder, frame, rgb, capture, foreground):
    key = Path(frame).stem
    image = np.uint8(rgb.cpu().numpy().clip(0, 1) * 255 + .5)
    mask = foreground.cpu().numpy()
    canvas = np.where(mask[..., None], .42 * image + .58 * np.array([187, 142, 255]), image)
    for suffix, pixels in (("capture", capture), ("rgb", image), ("seg", canvas.astype("uint8")),
                           ("mask", mask.astype("uint8") * 255)):
        Image.fromarray(pixels).save(folder / f"{key}-{suffix}.png")


def main(projects, method, output, steps, ply=None):
    start = perf_counter()
    torch.manual_seed(318)
    data = projects / "datasets/tum/E226"
    train = (data / "train.txt").read_text().splitlines()
    test = (data / "test.txt").read_text().splitlines()
    if len(train) != 499 or len(test) != 72 or set(train) & set(test) or not set(DISPLAY) <= set(test):
        raise ValueError("Expected the original E226 train and test split")
    if ply is None:
        ply = projects / "FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply"
    cloud, degree = load_cloud(ply)
    cloud = {key: value.detach() for key, value in cloud.items()}
    width, height, k, views = models(data)
    output.mkdir(parents=True, exist_ok=False)
    before = perf_counter()
    if method == "saga":
        feature, names, details = fit_saga(projects, data, cloud, k, views, train, steps)
        np.save(output / "labels.npy", feature.cpu().numpy())

        def segment(frame):
            probability, _, _ = raster(cloud, views[frame], k, width, height, degree, feature[:, None])
            return probability[..., 0] >= .5
    else:
        from tum_langsplat_features import fit_language

        segment, names, details = fit_language(projects, data, cloud, k, views, train, width, height, steps, output)
    train_seconds = elapsed(before)
    before = perf_counter()
    scores = []
    with torch.no_grad():
        for frame in test:
            rgb, alpha, _ = raster(cloud, views[frame], k, width, height, degree)
            coverage = alpha[..., 0] >= .5
            foreground = segment(frame) & coverage
            scores.append(dict(frame=frame, coverage=float(coverage.float().mean()),
                               foreground_pixels=int(foreground.sum())))
            if frame in DISPLAY:
                emit_output(output, frame, rgb, open_rgb(data / "images" / frame), foreground)
    summary = dict(method=method, source_ply=str(ply), pose_source="TUM motion capture",
                   train_frames=names, test_frames=test,
                   display_frames=DISPLAY, gaussians=len(cloud["means"]), feature_s=train_seconds,
                   eval_s=elapsed(before), wall_s=elapsed(start), steps=steps, details=details, views=scores)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("train_frames", "test_frames", "views")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument("method", choices=("saga", "langsplat"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--ply", type=Path, help="Use a different TUM Desk reconstruction in the E226 coordinate frame")
    main(**vars(parser.parse_args()))
