"""Ablate global visibility and hard ownership separately on E060 coordinates."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from eval_world import evaluate
from merge_fast import gpu, save, ownership, world_points, transform
from run import read_fast_cameras


@torch.inference_mode()
def main(data, base, source, out, mode):
    start = perf_counter()
    torch.set_num_threads(2)
    assert mode in ('gate', 'soft', 'fullgate', 'rawsoft', 'hardsoft', 'nearest')
    hard = mode in ('gate', 'hardsoft')
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((base/'protocol.json').read_text())
    info = json.loads((source/'merge.json').read_text())
    wh = json.loads((base/'summary.json').read_text())['processed_wh']
    groups = plan['submaps']
    keys = [n for g in groups for n in g['keys']]
    poses = read_fast_cameras(data, keys)[0].reshape(len(groups), -1, 4, 4)
    folders = [base/f'submap-{i:03}' for i in range(len(groups))]
    ks = np.stack([np.load(f/'scene.npz')['intrinsics'] for f in folders])
    blocks = []
    offset = 0
    if hard:
        original = torch.load(source/'world.pt', weights_only=True, map_location='cuda')
    for i, folder in enumerate(folders):
        with np.load(folder/'scene.npz') as scene:
            p = world_points(scene, transform(scene, poses[i]))
        factor = info['calibration'][i]['factor'] if mode != 'rawsoft' else 1.
        center = gpu(poses[i, :, :3, 3].mean(0))
        if mode != 'rawsoft':
            p[:, :3] = (p[:, :3]-center)*factor+center
            p[:, 7:10] *= factor
        if hard:
            p = p[ownership(p, i, poses, ks, wh, 5.)]
            ref = original[offset:offset+len(p)]
            assert torch.equal(ref, p), i
            p = ref
        blocks.append(p)
        offset += len(p)
    if hard:
        assert offset == len(original)
    torch.cuda.synchronize()
    info.update(merge_s=perf_counter()-start, gaussians=offset, by_source=list(map(len, blocks)),
                applies_calibration=mode != 'rawsoft', hard_ownership=hard)
    if mode == 'soft':
        torch.save(torch.cat(blocks).cpu(), out/'world.pt')
    save(out/'merge.json', info)
    counts = []

    def select(i, target):
        if mode == 'nearest':
            counts.append(1)
            return blocks[i]
        dist = np.linalg.norm(poses[:, :, :3, 3]-target[:3, 3], axis=2)
        cosine = poses[:, :, :3, 2] @ target[:3, 2]
        if mode in ('gate', 'fullgate'):
            keep = ((dist < 4.) & (cosine > .5)).any(1)
            keep[i] = True
            ids = np.flatnonzero(keep)
            counts.append(len(ids))
            return torch.cat([blocks[j] for j in ids])
        # Retain two overlapping blocks. Interpolate optical thickness in time.
        t = len(counts)
        if not t:
            print('soft visibility', flush=True)
        pos = test_indices[t]
        left = max(0, min(len(groups)-2, int(np.searchsorted(centers, pos))-1))
        w = np.clip((pos-centers[left])/(centers[left+1]-centers[left]), 0., 1.)
        active = []
        for j, weight in ((left, 1-w), (left+1, w)):
            if weight > 0:
                chunk = blocks[j].clone()
                chunk[:, 10] = 1-(1-chunk[:, 10]).clamp_min(1e-7).pow(float(weight))
                active.append(chunk)
        counts.append(len(active))
        return torch.cat(active)

    order = {n: i for i, n in enumerate((data/'frames.txt').read_text().splitlines())}
    centers = [np.mean([order[n] for n in g['keys']]) for g in groups]
    test_indices = [order[n] for g in groups for n in g['tests']]
    evaluate(data, base, out, None, info, plan, wh, start, select)
    save(out/'visibility.json', dict(mode=mode, mean_blocks=np.mean(counts), counts=counts))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
