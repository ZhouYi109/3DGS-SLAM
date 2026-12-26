"""Test cross-view free-space violations in a static merged map."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from eval_world import evaluate
from lidar_merge import load_scans, samples
from merge_fast import gpu, save
from run import read_fast_cameras


def evidence(p, poses, k, depth):
    # Conservative front depth in a local window, ignoring missing returns.
    z = -F.max_pool2d(-depth[:, None], 21, 1, 10)[:, 0]
    density = F.avg_pool2d(torch.isfinite(depth).float()[:, None], 21, 1, 10)[:, 0]
    z[density*441 < 2] = 0
    z[~torch.isfinite(z)] = 0
    views = gpu(np.linalg.inv(poses)[:, :3])
    _, h, w = z.shape
    output = []
    for block in p.split(65536):
        x, y, d = (views[:, :, :3] @ block[:, :3].T.contiguous()+views[:, :, 3:]).unbind(1)
        u = x/d*k[0, 0]+k[0, 2]
        v = y/d*k[1, 1]+k[1, 2]
        valid = (d > .1) & (d < 40) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        ix = (v.int()*w+u.int()).clamp_(0, h*w-1).long()
        ref = z.flatten(1).gather(1, ix)
        margin = .12+.035*d
        conflicts = (valid & (ref > d+margin)).sum(0)
        support = (valid & (ref > 0) & ((ref-d).abs() < margin)).sum(0)
        output.append(torch.stack([conflicts, support], 1).short())
    return torch.cat(output)


@torch.inference_mode()
def main(data, base, runs, source, out):
    start = perf_counter()
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((source/'merge.json').read_text())
    plan = json.loads((base/'protocol.json').read_text())
    wh = json.loads((base/'summary.json').read_text())['processed_wh']
    keys = plan['keyframes']
    poses = read_fast_cameras(data, keys)[0]
    scans = load_scans(data, runs, set(keys))
    k = np.load(base/'submap-000/scene.npz')['intrinsics'][0]
    depth = gpu(np.stack([samples(scans[n], pose, k, wh) for n, pose in zip(keys, poses)]))
    rows, cols = torch.meshgrid(torch.arange(wh[1], device='cuda'),
                                torch.arange(wh[0], device='cuda'), indexing='ij')
    depth[:, (rows*7+cols*13) % 5 == 0] = torch.inf
    p = torch.load(source/'world.pt', weights_only=True, map_location='cuda')
    votes = evidence(p, poses, k, depth)
    bad, good = votes.unbind(1)
    keep = (bad < 2) | (good >= bad)
    merged = p[keep]
    torch.cuda.synchronize()
    info.update(carve_s=perf_counter()-start, before_carve=len(p), gaussians=len(merged),
                merge_s=info['merge_s']+perf_counter()-start)
    print(len(p), len(merged), info['carve_s'], flush=True)
    torch.save(merged.cpu(), out/'world.pt')
    save(out/'merge.json', info)
    del p, votes
    torch.cuda.empty_cache()
    evaluate(data, base, out, merged, info, plan, wh, start)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
