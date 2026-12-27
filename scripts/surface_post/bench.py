"""Prepare MID360 geometry probes. All probe scans belong to held-out cameras."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from gsplat import rasterization
from lidar_merge import load_scans, samples, render_depth
from merge_fast import gpu, splats
from run import read_fast_cameras

DATA = Path('../datasets/mid360/E038')
RUN = Path('../InfiniSplat-v2/runs')
BASE = RUN/'E057'
WH = (518, 322)


def read():
    plan = json.loads((BASE/'protocol.json').read_text())
    groups = plan['submaps']
    keys = plan['keyframes']
    names = [n for g in groups for n in g['tests']]
    assert len(keys) == 331 and len(set(names)) == 992 and not set(keys).intersection(names)
    poses = read_fast_cameras(DATA, keys+names)[0]
    k = np.load(BASE/'submap-000/scene.npz')['intrinsics'][0]
    for i, g in enumerate(groups):
        cam = np.load(BASE/f'submap-{i:03}/test_cameras.npz')
        assert cam['image'].tolist() == g['tests'] and np.allclose(cam['intrinsics'], k)
    info = json.loads((RUN/'E068/merge.json').read_text())
    near = [plan['near_plane']*info['meters_per_unit'][i] for i, g in enumerate(groups)
            for n in g['tests']]
    return plan, keys, names, poses, k, near


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def path(exp):
    folder = Path('runs')/exp
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def geometry(z, alpha, truth):
    # Save every return including uncovered pixels to avoid masking bad predictions.
    valid = torch.isfinite(truth)
    return torch.stack([z[valid], alpha[valid], truth[valid]], 1)


def stats(probe, ref=None):
    z, alpha, truth = probe.T
    valid = alpha >= .85
    if ref is not None:
        assert torch.equal(truth, ref[:, 2])
        valid &= ref[:, 1] >= .85
    def measure(d):
        err = (d[valid] / truth[valid] - 1).abs()
        return dict(mean=float(err.mean()), median=float(err.median()),
                    rmse_m=float((d[valid]-truth[valid]).square().mean().sqrt()))
    result = dict(returns=len(z), count=int(valid.sum()), coverage=float((alpha >= .85).float().mean()),
                  inlier=float(((alpha >= .85) & ((z/truth-1).abs() < .05)).float().mean()), **measure(z))
    if ref is not None:
        result['reference'] = measure(ref[:, 0])
    return result


@torch.no_grad()
def reference():
    from visibility import selector
    from render_surface import frustum
    plan, keys, names, poses, k, near = read()
    cam = poses[len(keys):]
    scans = load_scans(DATA, Path('../FAST-LIVO2/runs'), set(names))
    truth = torch.stack([torch.from_numpy(samples(scans[n], p, k, WH)) for n,p in zip(names, cam)])
    out = path('E086')
    torch.save(truth, out/'lidar.pt')
    truth = truth.cuda()
    views = gpu(np.linalg.inv(cam))
    devk = gpu(k)[None]
    results = {}
    for tag, source in [('E072','E069'), ('E069','E069'), ('E068-global','E068')]:
        t = clock()
        src = RUN/source
        meta = json.loads((src/'merge.json').read_text())
        p = torch.load(src/'world.pt', map_location='cuda', weights_only=True)
        select = selector(p, meta, DATA, plan, src, 'pose', k) if tag == 'E072' else frustum(p,k,WH)
        start = clock()
        rows = []
        for i, pose in enumerate(cam):
            z, a = render_depth(select(i, pose), views[i:i+1], devk, WH, near[i])
            rows.append(geometry(z[0], a[0], truth[i]))
        probe = torch.cat(rows)
        stop = clock()
        results[tag] = dict(**stats(probe), test_s=stop-start, wall_s=stop-t)
        print(tag, results[tag], flush=True)
        torch.save(probe.cpu(), out/(tag+'.pt'))
        (out/'geometry.json').write_text(json.dumps(results, indent=2))
        del select, p


if __name__ == '__main__':
    torch.set_num_threads(2)
    reference()
