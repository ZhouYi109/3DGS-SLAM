"""Run SemGauss-SLAM semantic BA on the same chronological RGB-D replay as SGS-SLAM."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml


def main(projects, output):
    start = perf_counter()
    upstream = projects / "SemGauss-SLAM/upstream"
    weights = projects / "SemGauss-SLAM/weights/dinov2_replica.pth"
    parent = projects / "ObjectUpdate/runs"
    with np.load(parent / "E259/input/visit2.npz") as data:
        fit = int(data["fit"])
        order = np.argsort(data["times"][:fit])
        indices = data["indices"][:fit][order].tolist()
        poses, k = data["poses"][:fit], data["K"]
        images, depths = data["rgb"][:fit, ::2, ::2], data["depth"][:fit]
    with np.load(parent / "E260/sam2-v2/fit_masks.npz") as data:
        masks = data["old"]
    base = output / "rgbd/kitchen"
    for name in ("rgb", "depth", "semantic_remap"):
        (base / name).mkdir(parents=True, exist_ok=False)
    height, width = images.shape[1:3]
    for i, j in enumerate(order):
        depth = np.where(np.isfinite(depths[j]), depths[j], 0.)
        depth = np.rint(depth*5000).astype(np.uint16)
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
        labels = cv2.resize(masks[j], (width, height), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(base / f"rgb/rgb_{i:04}.png"), cv2.cvtColor(images[j], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(base / f"depth/depth_{i:04}.png"), depth)
        cv2.imwrite(str(base / f"semantic_remap/{i:04}.png"), labels)
    np.savetxt(base / "traj.txt", poses[order].reshape(-1, 16))
    intrinsics = dict(image_height=height, image_width=width, fx=float(2*k[0, 0]), fy=float(2*k[1, 1]),
                      cx=float(2*k[0, 2]), cy=float(2*k[1, 2]), png_depth_scale=5000, crop_edge=0)
    camera_cfg = output / "camera.yaml"
    camera_cfg.write_text(yaml.safe_dump(dict(dataset_name="replica", camera_params=intrinsics)))
    cfg = output / "run_config.py"
    cfg.write_text("import runpy\n"
                   f"config = runpy.run_path({str(upstream / 'configs/replica/replica.py')!r})['config']\n"
                   f"config.update(workdir={str(output)!r}, run_name='validation', eval_every=1, "
                   "save_checkpoints=False, BA_every=12, BA_iters=3)\n"
                   f"config['model'].update(pretrained_model_path={str(weights)!r}, H={height}, W={width})\n"
                   f"config['data'].update(basedir={str(output / 'rgbd')!r}, sequence='kitchen', "
                   f"gradslam_data_cfg={str(camera_cfg)!r}, desired_image_height={height}, "
                   f"desired_image_width={width}, end={fit}, num_frames={fit})\n"
                   "config['tracking']['visualize_tracking_loss'] = False\n")
    prepared = perf_counter()
    sys.path[:0] = [str(upstream), str(upstream / "segmentation/facebookresearch_dinov2_main")]
    os.chdir(upstream)
    from utils import eval_utils

    stages = {}
    official_eval = eval_utils.eval

    def timed_eval(*args, **kwargs):
        torch.cuda.synchronize()
        before = perf_counter()
        stages["training_s"] = before-prepared
        result = official_eval(*args, **kwargs)
        torch.cuda.synchronize()
        stages["evaluation_s"] = perf_counter()-before
        return result

    eval_utils.eval = timed_eval
    entry = upstream / "sem_gauss.py"
    sys.argv = [str(entry), str(cfg)]
    with (output / "stock.log").open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        runpy.run_path(str(entry), run_name="__main__")
    result = output / "validation"
    with np.load(result / "params.npz", allow_pickle=False) as params:
        count = len(params["means3D"])
    meta = dict(frames=indices, train_frames=fit, replay_frames=fit, gaussians=count,
                preparation_s=prepared-start, wall_s=perf_counter()-start, **stages)
    for key in ("psnr", "ssim", "lpips", "l1"):
        meta[key] = float(np.mean(np.loadtxt(result / "eval" / f"{key}.txt")))
    meta["ate_cm"] = float(np.loadtxt(result / "eval/Average.txt")[0])
    (output / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
