"""Static pinhole adaptation of NVIDIA Instant NuRec's frustum ownership."""
from eval_world import evaluate
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from run import read_fast_cameras


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def transform(scene, world):
    # Invert the same world-to-normalized similarity used by run.py.
    local = scene["c2w"].astype(float)
    r = Rotation.from_matrix(world[:, :3, :3] @ local[:, :3, :3].transpose(0, 2, 1)).mean()
    x = r.apply(local[:, :3, 3])
    y = world[:, :3, 3]
    scale = ((y-y.mean(0))**2).sum() / ((x-x.mean(0))*(y-y.mean(0))).sum()
    offset = y.mean(0) - scale*x.mean(0)
    error = np.linalg.norm(scale*x + offset - y, axis=1).max()
    if not (scale > 0 and error < 1e-3):
        raise ValueError((scale, error))
    return r, scale, offset, error


def world_points(scene, tr):
    r, scale, offset, _ = tr
    xyz = gpu(scene["means"]) @ gpu(r.as_matrix()).T * scale + gpu(offset)
    q = gpu(scene["quats"])
    v, w = gpu(r.as_quat()[:3]).expand_as(q[:, 1:]), float(r.as_quat()[3])
    u, a = q[:, 1:], q[:, :1]
    quat = torch.cat([w*a-(v*u).sum(1, True), w*u+a*v+torch.linalg.cross(v, u)], 1)
    return torch.cat([xyz, quat, scale*gpu(scene["scales"]),
                      gpu(scene["opacities"]).reshape(-1, 1), gpu(scene["sh"]).reshape(-1, 3)], 1)


def ownership(points, index, poses, ks, wh, margin):
    # All four context frusta vote per chunk. Rank by center distance, not depth.
    n, views = poses.shape[:2]
    centers = gpu(poses[..., :3, 3].reshape(-1, 3))
    axes = gpu(poses[..., :3, :3].reshape(-1, 3, 3))
    k = gpu(ks.reshape(-1, 3, 3))
    masks = []
    for xyz in points[:, :3].split(16384):
        delta = xyz[None] - centers[:, None]
        x, y, z = (delta @ axes).unbind(2)
        visible = z > 0
        for j, coord in enumerate((x, y)):
            uv = coord * k[:, j, j, None] + z * k[:, j, 2, None]
            visible &= (uv >= 0) & (uv < wh[j]*z)
        d = torch.linalg.vector_norm(delta, dim=2).masked_fill_(~visible, 1e6)
        d = d.view(n, views, -1).amin(1)
        d[index].clamp_max_(1e5)
        dist, idx = d.topk(2, dim=0, largest=False)
        masks.append((idx[0] == index) | ((idx[1] == index) & (dist[1]-dist[0] < margin)))
    return torch.cat(masks)


def splats(p):
    return dict(means=p[:, :3].contiguous(), quats=p[:, 3:7].contiguous(),
                scales=p[:, 7:10].contiguous(), opacities=p[:, 10].contiguous(),
                colors=p[:, 11:].contiguous()[:, None])


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


@torch.inference_mode()
def main(data, base, out):
    start = perf_counter()
    torch.set_num_threads(2)
    plan = json.loads((base/"protocol.json").read_text())
    summary = json.loads((base/"summary.json").read_text())
    groups = plan["submaps"]
    assert plan["mode"] == "fast" and not plan.get("candidates")
    wh = summary["processed_wh"]
    out.mkdir(parents=True, exist_ok=True)
    keys = [k for g in groups for k in g["keys"]]
    poses = read_fast_cameras(data, keys)[0].reshape(len(groups), -1, 4, 4)
    folders = [base/f"submap-{i:03}" for i in range(len(groups))]
    transforms, ks = [], []
    for folder, world in zip(folders, poses, strict=True):
        with np.load(folder/"scene.npz") as scene:
            transforms.append(transform(scene, world))
            ks.append(scene["intrinsics"])
    ks = np.array(ks)
    blocks = []
    margin = 5.0
    for i, folder in enumerate(folders):
        with np.load(folder/"scene.npz") as scene:
            p = world_points(scene, transforms[i])
        mask = ownership(p, i, poses, ks, wh, margin)
        blocks.append(p[mask])
        if i % 10 == 0:
            print(i, len(p), len(blocks[-1]), flush=True)
    merged = torch.cat(blocks)
    counts = [len(b) for b in blocks]
    del blocks
    assert torch.isfinite(merged).all()
    torch.cuda.synchronize()
    build = perf_counter()-start
    torch.save(merged.cpu(), out/"world.pt")
    info = dict(gaussians=len(merged), by_source=counts, margin_m=margin,
                meters_per_unit=[tr[1] for tr in transforms],
                max_anchor_error_m=max(tr[3] for tr in transforms),
                merge_s=build, merge_with_save_s=perf_counter()-start)
    save(out/"merge.json", info)
    print("merged", len(merged), info["merge_with_save_s"], flush=True)
    evaluate(data, base, out, merged, info, plan, wh, start)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
