"""Validate similarity transforms before applying any ownership filtering."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from infinisplat.pipeline import prepare_images
from run import read_fast_cameras
from merge_fast import gpu, save, splats, transform, world_points


@torch.inference_mode()
def check(data, base, out):
    torch.set_num_threads(2)
    plan = json.loads((base/"protocol.json").read_text())
    scores = {row["image"]: float(row["PSNR"]) for row in csv.DictReader((base/"metrics.csv").open())}
    names = [n for g in plan["submaps"] for n in g["keys"] + g["tests"]]
    poses = dict(zip(names, read_fast_cameras(data, names)[0], strict=True))
    errors, holes = [], []
    for i, g in enumerate(plan["submaps"]):
        folder = base/f"submap-{i:03}"
        tests = g["tests"]
        with np.load(folder/"scene.npz") as scene:
            tr = transform(scene, np.stack([poses[n] for n in g["keys"]]))
            params = splats(world_points(scene, tr))
        with np.load(folder/"test_cameras.npz") as cam:
            k = gpu(cam["intrinsics"])
        view = gpu(np.linalg.inv(np.stack([poses[n] for n in tests])))
        gt = prepare_images([data/"images"/n for n in tests], 518, max_views=50)[0][0]
        for j in range(0, len(tests), 4):
            rgb, a, meta = rasterization(**params, viewmats=view[j:j+4], Ks=k[j:j+4],
                width=518, height=322, sh_degree=0, eps2d=.01,
                near_plane=plan["near_plane"]*tr[1], packed=True, rasterize_mode="classic",
                camera_model="pinhole", render_mode="RGB")
            del meta
            holes.extend((a < .9).float().mean((1, 2, 3)).tolist())
            diff = (rgb.clamp(0, 1)*255).round() - (gt[j:j+4].cuda().permute(0, 2, 3, 1)*255).round()
            psnr = -10*torch.log10((diff/255).square().mean((1, 2, 3)))
            errors.extend(abs(s-scores[n]) for s, n in zip(psnr.tolist(), tests[j:j+4], strict=True))
    result = dict(tests=len(errors), mean_abs_db=np.mean(errors), max_abs_db=max(errors),
                  low_alpha=np.mean(holes))
    print(result)
    save(out/"transform_check.json", result)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
