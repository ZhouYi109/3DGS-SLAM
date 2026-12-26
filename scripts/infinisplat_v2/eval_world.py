"""Render a whole merged scene at the baseline's held-out cameras."""
import json
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from gsplat import rasterization
from PIL import Image
from run import read_fast_cameras


@torch.inference_mode()
def evaluate(data, base, out, merged, info, plan, wh, start, select=None):
    from infinisplat.pipeline import prepare_images
    from lpipsPyTorch import LPIPS
    from utils.image_utils import ImageMetrics
    from merge_fast import gpu, splats, save

    lp = LPIPS().cuda().eval()
    args = splats(merged) if select is None else None
    (out/"render").mkdir(exist_ok=True)
    before = {r["image"]: r for r in csv.DictReader((base/"metrics.csv").open())}
    names = [name for g in plan["submaps"] for name in g["tests"]]
    assert len(set(names)) == len(names) and set(names) == set(before)
    poses = read_fast_cameras(data, names)[0]
    rows = []
    torch.cuda.synchronize()
    t = perf_counter()
    for i, g in enumerate(plan["submaps"]):
        tests = g["tests"]
        metrics = ImageMetrics(lp)
        gt = prepare_images([data/"images"/n for n in tests], wh[0], max_views=50)[0][0]
        with np.load(base/f"submap-{i:03}/test_cameras.npz") as cams:
            assert cams["image"].tolist() == tests
            k = gpu(cams["intrinsics"])
        view = gpu(np.linalg.inv(poses[len(rows):len(rows)+len(tests)]))
        near = plan["near_plane"]*info["meters_per_unit"][i]
        batch_rows = []
        batch = 2 if select is None else 1
        for j in range(0, len(tests), batch):
            if select is not None:
                args = splats(select(i, poses[len(rows)+j]))
            rgb, alpha, meta = rasterization(
                **args, viewmats=view[j:j+batch], Ks=k[j:j+batch], width=wh[0], height=wh[1],
                sh_degree=0, eps2d=.01, near_plane=near, packed=True,
                rasterize_mode="classic", camera_model="pinhole", render_mode="RGB")
            del meta
            assert torch.isfinite(rgb).all()
            pred = rgb.clamp(0, 1).mul(255).round().byte()
            truth = gt[j:j+batch].cuda().mul(255).round().byte()
            metrics.add(zip(pred.permute(0, 3, 1, 2), truth, strict=True))
            holes = (alpha < .9).float().mean((1, 2, 3)).tolist()
            for n, im, h in zip(tests[j:j+batch], pred.cpu().numpy(), holes, strict=True):
                Image.fromarray(im).save(out/"render"/n, compress_level=1)
                batch_rows.append(dict(image=n, submap=i, holes=h))
        for key, vector in metrics.per_view_scores().items():
            for r, v in zip(batch_rows, vector.tolist(), strict=True):
                r[key] = v
                r["delta_"+key] = v-float(before[r["image"]][key])
        rows.extend(batch_rows)
        if i % 10 == 0:
            print("rendered", len(rows), perf_counter()-t, rows[-1], flush=True)
    torch.cuda.synchronize()
    test = perf_counter()-t
    with (out/"metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = dict(tests=len(rows), gaussians=info["gaussians"], merge_s=info["merge_s"],
                  test_s=test, wall_s=perf_counter()-start)
    for key in list(rows[0])[2:]:
        result[key] = float(np.mean([r[key] for r in rows]))
    save(out/"summary.json", result)
    print(result, flush=True)
