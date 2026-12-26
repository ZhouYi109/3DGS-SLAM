"""Fit local radial corrections using only the E060 calibration split."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from lidar_merge import load_scans, samples, render_depth
from merge_fast import gpu, save
from run import read_fast_cameras
from eval_world import evaluate


def local_field(z, alpha, lidar, hold):
    # Accumulate robust log-depth residuals in a bilateral grid (u,v,log z).
    n, h, w = z.shape
    ratio = lidar/z.clamp_min(.01)-1
    mask = (~hold) & (alpha > .9) & (ratio.abs() < .13)
    b, y, x = torch.where(mask)
    d = z[b, y, x]
    r = ratio[b, y, x]
    weights = 1/(1+(r/.065)**2)
    gw, gh, gd = (w+7)//8, (h+7)//8, 36
    cells = z.new_zeros((n*gd*gh*gw, 2))
    index = ((b*gd+(d.log()*8+3).long().clamp(0, gd-1))*gh+y//8)*gw+x//8
    cells.index_add_(0, index, torch.stack([r*weights, weights], 1))
    grid = cells.view(n, gd, gh, gw, 2).permute(0, 4, 1, 2, 3)
    for size in [(3, 5, 5), (1, 3, 3)]:
        grid = F.avg_pool3d(grid, size, stride=1, padding=tuple(k//2 for k in size))
    return grid*75


def local_update(p, poses, k, depth, near, wh, hold):
    view, k = gpu(np.linalg.inv(poses)), gpu(k)
    z, alpha = render_depth(p, view, k, wh, near)
    field = local_field(z, alpha, depth, hold)
    _, _, gd, gh, gw = field.shape
    ray = p[:, :3]-gpu(poses[:, :3, 3].mean(0))
    num, den = torch.zeros_like(ray[:, 0]), torch.zeros_like(ray[:, 0])
    for j in range(len(poses)):
        cam = p[:, :3] @ view[j, :3, :3].T + view[j, :3, 3]
        d = cam[:, 2].clamp_min(.01)
        u, v = ((cam @ k[j].T)[:, :2]/d[:, None]).unbind(1)
        inside = (u >= 0) & (u < wh[0]) & (v >= 0) & (v < wh[1])
        x, y = u.long().clamp(0, wh[0]-1), v.long().clamp(0, wh[1]-1)
        surface = z[j, y, x]
        valid = inside & (alpha[j, y, x] > .8) & ((surface-d).abs() < .1*d+.05)
        xyz = torch.stack([u/(8*gw), v/(8*gh), (d.log()*8+3)/gd], 1)
        a, b = F.grid_sample(field[j:j+1], (2*xyz-1).view(1, 1, 1, -1, 3),
                             align_corners=False).view(2, -1)
        num += valid*a
        den += valid*b
    frac = (.8*num/(den+1.5)).clamp(-.07, .07)
    p[:, :3] += ray*frac[:, None]
    p[:, 7:10] *= 1+frac[:, None]
    new, confidence = render_depth(p, view, k, wh, near)
    keep = hold & torch.isfinite(depth) & (alpha > .85) & (confidence > .85)
    err = torch.stack([(t[keep]/depth[keep]-1).abs() for t in (z, new)])
    new[confidence < .85] = 0
    return err.cpu(), new.half().cpu(), int((frac.abs() > .001).sum())


@torch.inference_mode()
def main(data, base, tracks, source, out):
    start = perf_counter()
    torch.set_num_threads(2)
    plan = json.loads((base/'protocol.json').read_text())
    wh = json.loads((base/'summary.json').read_text())['processed_wh']
    meta = json.loads((source/'merge.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    keys = [n for g in plan['submaps'] for n in g['keys']]
    poses = read_fast_cameras(data, keys)[0].reshape(-1, 4, 4, 4)
    scans = load_scans(data, tracks, set(keys))
    p = torch.load(source/'world.pt', weights_only=True, map_location='cuda')
    blocks = p.split(meta['by_source'])
    y, x = torch.meshgrid(torch.arange(wh[1], device='cuda'),
                          torch.arange(wh[0], device='cuda'), indexing='ij')
    hold = (7*y+13*x) % 5 == 0
    errors, refs, moved = [], [], []
    for i, block in enumerate(blocks):
        k = np.load(base/f'submap-{i:03}/scene.npz')['intrinsics']
        depth = gpu(np.stack([samples(scans[n], c, a, wh) for n, c, a in
                              zip(plan['submaps'][i]['keys'], poses[i], k, strict=True)]))
        near = plan['near_plane']*meta['meters_per_unit'][i]
        err, ref, count = local_update(block, poses[i], k, depth, near, wh, hold)
        errors.append(err)
        refs.append(ref)
        moved.append(count)
    err = torch.cat(errors, 1).numpy()
    assert torch.isfinite(p).all()
    info = dict(meters_per_unit=meta['meters_per_unit'], by_source=meta['by_source'],
                gaussians=len(p), merge_s=perf_counter()-start,
                median_abs_rel=np.median(err, 1).tolist(), mean_abs_rel=err.mean(1).tolist(),
                samples=err.shape[1], moved=sum(moved))
    print(info['median_abs_rel'], info['mean_abs_rel'], info['moved'], flush=True)
    torch.save(p.cpu(), out/'world.pt')
    torch.save(torch.stack(refs), out/'depth.pt')
    save(out/'merge.json', info)
    evaluate(data, base, out, None, info, plan, wh, start, lambda i, pose: blocks[i])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
