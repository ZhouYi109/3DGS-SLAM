"""Prepare a semantic RGB-D smoke test for the original SGS-SLAM entry point."""

import argparse
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from time import perf_counter
import json
import os
import runpy
import sys

import cv2
import numpy as np
import yaml


def main(projects, output):
    start = perf_counter()
    root = projects / "SGS-SLAM/upstream"
    parent = projects / "ObjectUpdate/runs"
    with np.load(parent / "E259/input/visit2.npz") as data:
        fit = int(data["fit"])
        colors = data["rgb"][:fit, ::2, ::2]
        depth = data["depth"][:fit]
        poses = data["poses"][:fit]
        k = data["K"]
        order = np.argsort(data["times"][:fit])
        indices = data["indices"][:fit][order].tolist()
    with np.load(parent / "E260/sam2-v2/fit_masks.npz") as data:
        masks = data["old"]
    base = output / "rgbd/kitchen"
    for folder in ("frames", "depths", "semantic_ids", "semantic_colors"):
        (base / folder).mkdir(parents=True, exist_ok=False)
    palette = np.random.default_rng(261).integers(32, 255, size=(9, 3), dtype=np.uint8)
    palette[0] = 0
    for i, j in enumerate(order):
        image, z, mask = colors[j], depth[j], masks[j]
        nearest = lambda a: cv2.resize(a, (320, 240), interpolation=cv2.INTER_NEAREST)
        z = nearest(np.rint(np.where(np.isfinite(z), z, 0) * 5000).astype(np.uint16))
        mask = nearest(mask)
        for dest, pixels in (
            (f"frames/frame{i:04}.jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR)),
            (f"depths/depth{i:04}.png", z),
            (f"semantic_ids/semantic_id{i:04}.png", mask),
            (f"semantic_colors/semantic_color{i:04}.png", palette[mask][..., ::-1]),
        ):
            if not cv2.imwrite(str(base / dest), pixels):
                raise RuntimeError(f"Could not write {dest}")
    np.savetxt(base / "traj.txt", poses[order].reshape(-1, 16))
    intrinsics = dict(image_height=240, image_width=320, fx=float(2 * k[0, 0]), fy=float(2 * k[1, 1]),
                      cx=float(2 * k[0, 2]), cy=float(2 * k[1, 2]), png_depth_scale=5000, crop_edge=0)
    camera = output / "camera.yaml"
    camera.write_text(yaml.safe_dump(dict(dataset_name="replica", camera_params=intrinsics)), encoding="utf-8")
    config_file = output / "smoke_config.py"
    config_file.write_text(
        "import runpy\n"
        f"config = runpy.run_path({str(root / 'configs/replica/slam.py')!r})['config']\n"
        f"config.update(workdir={str(output)!r}, run_name='validation', use_wandb=False, "
        "eval_every=1, save_checkpoints=False)\n"
        f"config['data'].update(basedir={str(output / 'rgbd')!r}, sequence='kitchen', "
        f"gradslam_data_cfg={str(camera)!r}, desired_image_height=240, desired_image_width=320, "
        f"end={fit}, num_frames={fit}, num_semantic_classes=9)\n"
        "config['viz']['enter_interactive_post_online'] = False\n",
        encoding="utf-8",
    )
    ready = perf_counter()
    sys.path.insert(0, str(root))
    os.chdir(root)
    from utils import eval_helpers

    times = {}
    stock_eval = eval_helpers.eval

    def timed_eval(*args, **kwargs):
        eval_start = perf_counter()
        times["tracking_mapping_s"] = eval_start - ready
        result = stock_eval(*args, **kwargs)
        times["evaluation_s"] = perf_counter() - eval_start
        return result

    eval_helpers.eval = timed_eval
    entry = root / "scripts/slam.py"
    sys.argv = [str(entry), str(config_file)]
    with (output / "smoke.log").open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        runpy.run_path(str(entry), run_name="__main__")
    result = output / "validation"
    with np.load(result / "params.npz") as params:
        count = len(params["means3D"])
        if not np.isfinite(params["means3D"]).all() or not np.isfinite(params["cam_trans"]).all():
            raise RuntimeError("Non-finite map or camera trajectory")
    summary = dict(frames=indices, gaussians=count, input_s=ready-start, run_s=perf_counter()-ready, **times)
    for metric in ("psnr", "ssim", "lpips", "l1", "miou"):
        values = np.loadtxt(result / "eval" / f"{metric}.txt")
        summary[metric] = float(np.mean(values))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument("output", type=Path)
    parsed = parser.parse_args()
    main(parsed.projects, parsed.output)
