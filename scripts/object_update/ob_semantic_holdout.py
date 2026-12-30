"""Render existing semantic SLAM checkpoints on independent TUM views."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import conv2d, normalize, one_hot

from run_ob_baselines import gpu, render, rgb_scores, sync


def holdout(checkpoint, data, geometry, palette, decoder, output, perceptual):
    start = perf_counter()
    with np.load(checkpoint) as params:
        np.testing.assert_allclose(params["gt_w2c_all_frames"], geometry, atol=1e-5)
        cloud = dict(means=gpu(params["means3D"]), colors=gpu(params["rgb_colors"]),
                     quats=normalize(gpu(params["unnorm_rotations"]), dim=1),
                     opacities=gpu(params["logit_opacities"]).sigmoid().flatten(),
                     scales=gpu(params["log_scales"]).exp().expand(-1, 3).contiguous())
        if decoder is None:
            features = one_hot(gpu(params["semantic_ids"], torch.long), len(palette)).float()
        else:
            features = gpu(params["sem_labels"])
    colors = torch.cat((cloud["colors"], features), dim=1)
    output.mkdir()
    samples, errors = [], []
    instances = {}
    total = 0
    for i in range(int(data["fit"]), len(data["indices"])):
        pixels, alpha = render(cloud, data, i, colors=colors)
        covered = (alpha >= .5).cpu().numpy()
        logits = pixels[..., 3:-1]
        if decoder is not None:
            logits = conv2d(logits.permute(2, 0, 1)[None], *decoder, padding=1)[0].permute(1, 2, 0)
        labels = logits.argmax(2).cpu().numpy()
        labels[~covered] = 0
        rgb, depth = pixels[..., :3].clamp(0, 1).cpu().numpy(), pixels[..., -1].cpu().numpy()
        samples.append((i, (rgb, depth, labels)))
        mask = np.isfinite(data["depth"][i])
        total += int(mask.sum())
        valid = mask & covered
        errors.append(depth[valid] - data["depth"][i][valid])
        if decoder is None:
            for instance in np.unique(data["truth"][i]):
                if instance == 0:
                    continue
                truth, pred = data["truth"][i] == instance, labels == instance
                tally = instances.setdefault(int(instance), [0, 0])
                tally[0] += int((truth & pred).sum())
                tally[1] += int((truth | pred).sum())
        source = data["rgb"][i, ::4, ::4]
        overlay = np.where(labels[..., None] > 0, .55 * source + .45 * palette[labels], source)
        path = output / f'{data["indices"][i]:04d}.png'
        Image.fromarray(overlay.astype(np.uint8)).resize((320, 240), Image.Resampling.NEAREST).save(path)
    error = np.concatenate(errors)
    metrics = rgb_scores(samples, data, perceptual)
    metrics.update(coverage=float(len(error) / total), depth_mae_m=float(np.abs(error).mean()),
                   depth_rmse_m=float(np.sqrt(np.mean(error**2))), depth_hits=len(error),
                   depth_total=total, gaussians=len(cloud["means"]), evaluation_wall_s=sync(start))
    if instances:
        metrics["instance_iou"] = {key: nums[0] / nums[1] for key, nums in instances.items()}
    return metrics


@torch.no_grad()
def main(projects, output):
    from lpipsPyTorch import LPIPS

    start = perf_counter()
    with np.load(projects / "ObjectUpdate/runs/E259/input/visit2.npz") as stored:
        data = dict(stored)
    fit = int(data["fit"])
    order = np.argsort(data["times"][:fit])
    data["poses"] = np.linalg.inv(data["poses"][order[0]]) @ data["poses"]
    geometry = np.linalg.inv(data["poses"][order])
    weights = torch.load(projects / "SemGauss-SLAM/weights/dinov2_replica.pth",
                         map_location="cpu", weights_only=True, mmap=True)
    decoder = [gpu(weights[f"segmentation_conv.3.{name}"]) for name in ("weight", "bias")]
    del weights
    perceptual = LPIPS(net_type="vgg").cuda().eval()
    instance_palette = np.random.default_rng(261).integers(32, 255, size=(9, 3), dtype=np.uint8)
    class_palette = np.random.default_rng(269).integers(32, 255, size=(len(decoder[1]), 3), dtype=np.uint8)
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(train_frames=data["indices"][order].tolist(),
                   test_frames=data["indices"][fit:].tolist())
    for name, checkpoint, palette, head in (
        ("sgs", "SGS-SLAM/runs/E262-b/validation/params.npz", instance_palette, None),
        ("semgauss", "SemGauss-SLAM/runs/E269-f/validation/params.npz", class_palette, decoder),
    ):
        summary[name] = holdout(projects / checkpoint, data, geometry, palette, head, output / name, perceptual)
    summary["wall_s"] = sync(start)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
