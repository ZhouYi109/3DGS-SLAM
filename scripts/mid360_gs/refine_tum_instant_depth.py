"""Apply a short RGB and depth refinement to an InstantGS checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from predict_tum_spnet import sparse_depth
from score_tum_rgbd import PlyData, load_cloud, rasterization, tensor
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


def load_frame(data, index, name, mode, completion, depth_range, image_shape):
    with Image.open(data / "images" / name) as image:
        rgb = np.array(image.convert("RGB"))
    if mode == "rgb":
        return rgb, None, None
    measured = sparse_depth(data / "training_packets" / f"{name}.bin", image_shape)
    observed = measured > 0
    if mode == "observed":
        return rgb, measured, observed
    filled = np.fromfile(completion / f"{index:04d}.f32", dtype="<f4").reshape(image_shape)
    near, far = depth_range
    filled = np.where(np.isfinite(filled) & (filled >= near) & (filled <= far), filled, 0.)
    return rgb, np.where(observed, measured, filled), observed


def refine(args):
    started = perf_counter()
    data = args.data
    train = (data / "train.txt").read_text().splitlines()
    test = (data / "test.txt").read_text().splitlines()
    if len(set(train)) != 499 or len(set(test)) != 72 or set(train) & set(test):
        raise ValueError("Expected the frozen 499/72 TUM split")
    if args.mode == "full":
        entries = json.loads((args.completion / "summary.json").read_text())["frames"]
        if [row["frame"] for row in entries] != train:
            raise ValueError("Full SPNet predictions must match the original training order")
    depth_range = json.loads((data / "protocol.json").read_text())["depth_range"]
    intr, = read_intrinsics_binary(str(data / "sparse/0/cameras.bin")).values()
    cameras = {c.name: c for c in read_extrinsics_binary(str(data / "sparse/0/images.bin")).values()}
    views = np.broadcast_to(np.eye(4), (len(train), 4, 4)).copy()
    for i, name in enumerate(train):
        view = cameras[name]
        views[i, :3, :3] = qvec2rotmat(view.qvec)
        views[i, :3, 3] = view.tvec
    views = tensor(views)
    fx, fy, cx, cy = intr.params
    k = tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    inputs, sh_degree = load_cloud(args.model)
    initial = inputs.pop("means").detach()
    inputs = {key: value.detach().contiguous() for key, value in inputs.items()}
    means = torch.nn.Parameter(initial.clone().contiguous())
    optimizer = torch.optim.Adam([means], lr=.002, fused=True)
    order = np.random.default_rng(282).permutation(len(train))
    batches = [order[i:i + 4] for i in range(0, len(train), 4)]

    def load_batch(rows):
        frames = [load_frame(data, int(i), train[i], args.mode, args.completion, depth_range,
                             (intr.height, intr.width)) for i in rows]
        rgb, depth, observed = zip(*frames, strict=True)
        if args.mode == "rgb":
            return np.stack(rgb), None, (0, 0)
        depth = np.stack(depth)
        n_measured = int(np.count_nonzero(observed))
        return np.stack(rgb), depth, (n_measured, int(np.count_nonzero(depth)) - n_measured)

    counts = np.zeros(2, dtype=np.int64)
    contributing = torch.zeros((), device="cuda", dtype=torch.int64)
    torch.cuda.synchronize()
    loop_start = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as prefetch:
        pending = prefetch.submit(load_batch, batches[0])
        for step, rows in enumerate(batches):
            rgb, depth, count = pending.result()
            if step + 1 < len(batches):
                pending = prefetch.submit(load_batch, batches[step + 1])
            counts += count
            optimizer.param_groups[0]["lr"] = .0005 + .0015 * (1 - step / (len(batches) - 1))
            optimizer.zero_grad(set_to_none=True)
            rendered, alpha, _ = rasterization(
                means=means, **inputs, viewmats=views[rows], Ks=k.expand(len(rows), -1, -1).contiguous(),
                width=intr.width, height=intr.height, sh_degree=sh_degree, packed=True,
                render_mode="RGB+ED", eps2d=.3,
            )
            loss = F.l1_loss(rendered[..., :3], tensor(rgb) / 255.)
            if depth is not None:
                target = tensor(depth)
                valid = (target > 0) & (alpha[..., 0].detach() >= .5)
                depth_error = F.smooth_l1_loss(rendered[..., 3], target, beta=.03, reduction="none")
                support = valid.sum()
                contributing += support
                loss = loss + args.weight * (depth_error * valid).sum() / support.clamp_min(1)
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    loop_s = perf_counter() - loop_start
    xyz = means.detach().cpu().numpy()
    if not np.isfinite(xyz).all():
        raise ValueError("Refinement produced nonfinite Gaussian positions")
    # Keep InstantGS's original vertex order and quantized SH storage.
    ply = PlyData.read(args.model)
    for axis, column in zip("xyz", xyz.T, strict=True):
        ply["vertex"].data[axis] = column
    ply.write(args.output / "refined.ply")
    movement = torch.linalg.vector_norm(means.detach() - initial, dim=1)
    summary = dict(
        mode=args.mode, steps=len(batches), train_frames=len(train), depth_weight=args.weight,
        observed_targets=int(counts[0]), completed_targets=int(counts[1]),
        contributing_depth_targets=int(contributing), gaussians=len(xyz),
        displacement_median_m=float(movement.median()), displacement_p95_m=float(torch.quantile(movement, .95)),
        loop_s=loop_s, wall_s=perf_counter() - started,
    )
    (args.output / "refine.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("rgb", "observed", "full"))
    parser.add_argument("--completion", type=Path)
    parser.add_argument("--weight", type=float, default=.25)
    args = parser.parse_args()
    if args.mode == "full" and args.completion is None:
        parser.error("--completion is required for full depth supervision")
    if args.weight <= 0:
        parser.error("--weight must be positive")
    refine(args)
