"""Associate surface samples across distinct blocks in metric world coordinates."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from gsplat.cuda._wrapper import quat_scale_to_covar_preci

from merge_fast import gpu, save
from run import read_fast_cameras


def visible(xyz, views, k, depth):
    """Best supported ray across the four source views, ignoring occluded rays."""
    conf = xyz.new_zeros(len(xyz))
    h, w = depth.shape[-2:]
    for v, z in zip(views, depth):
        p = xyz @ v[:3, :3].T + v[:3, 3]
        d = p[:, 2]
        u, y = ((p @ k.T)[:, :2]/d[:, None]).unbind(1)
        inside = (d > 0) & (u >= 0) & (u < w) & (y >= 0) & (y < h)
        ref = z[y.long().clamp(0,h-1), u.long().clamp(0,w-1)].float()
        err = (d-ref).abs()/(.06+.045*ref)
        conf = torch.maximum(conf, (inside & (ref > 0))/(1+err.square()))
    return conf


def normal(p):
    # The least-variance covariance axis is a normal proxy for flat splats.
    q = torch.nn.functional.normalize(p[:, 3:7], dim=1)
    axis = torch.nn.functional.one_hot(p[:, 7:10].argmin(1), 3).float()
    t = 2*torch.linalg.cross(q[:, 1:], axis)
    return axis + q[:, :1]*t + torch.linalg.cross(q[:, 1:], t)


def associate(p, source, cell, conf):
    # Rank within each source/voxel. At most one member of each source per group.
    _, idx = torch.sort(cell*128+source, stable=True)
    keys = cell[idx]*128+source[idx]
    ar = torch.arange(len(p), device=p.device)
    first = torch.where(keys != keys.roll(1), ar, 0).cummax(0).values
    rank = torch.empty_like(first)
    rank[idx] = ar-first
    _, group = torch.unique(cell*(int(rank.max())+1)+rank, return_inverse=True)
    score = conf*p[:, 10]+.05*p[:, 10]
    best = torch.full_like(score, -1).scatter_reduce_(0, group, score, 'amax')
    leader = torch.full_like(ar, len(p)).scatter_reduce_(
        0, group, torch.where(score == best[group], ar, len(p)), 'amin')[group]
    a, b = p, p[leader]
    normals = normal(p)
    na, nb = normals, normals[leader]
    delta = a[:, :3]-b[:, :3]
    sa, sb = a[:, 7:10].sort().values, b[:, 7:10].sort().values
    flat = (sa[:, 0] < .7*sa[:, 1]) & (sb[:, 0] < .7*sb[:, 1])
    plane = torch.maximum((delta*na).sum(1).abs(), (delta*nb).sum(1).abs())
    valid = (leader != ar) & (source != source[leader]) & (conf > .35) & (conf[leader] > .35)
    valid &= delta.norm(dim=1) < (.005+1.3*torch.minimum(sa[:, 1], sb[:, 1])).clamp_max(.036)
    valid &= ((sa/sb.clamp_min(1e-7)).log().abs() < 1.1).all(1)
    valid &= (~flat | (((na*nb).sum(1).abs() > .80) & (plane < .004+sa[:, 0]+sb[:, 0])))
    valid &= (a[:, 11:]-b[:, 11:]).norm(dim=1)*.282095 < .16
    owner = torch.where(valid, leader, ar)
    keep = owner == ar
    inv = (keep.long().cumsum(0)-1)[owner]
    merged = p[keep].clone()
    # Averages are taken only for associated surfaces, leaving other rows unchanged.
    contributors = torch.zeros_like(keep)
    contributors[leader[valid]] = True
    take = contributors | valid
    ids = inv[take]
    dst = inv[contributors]
    weight = (.05+p[take, 10]*conf[take])[:, None]
    total = weight.new_zeros(len(merged), 1).index_add_(0, ids, weight)
    weight /= total[ids]
    attr = p[take]
    mean = p.new_zeros(len(merged), 14).index_add_(0, ids, weight*attr)
    merged[dst, :3] = mean[dst, :3]
    merged[dst, 10:] = mean[dst, 10:]
    if len(ids):
        cov, _ = quat_scale_to_covar_preci(attr[:, 3:7].contiguous(), attr[:, 7:10].contiguous(),
                                           compute_preci=False)
        residual = (attr[:, :3]-mean[ids, :3]).unsqueeze(-1)
        moments = cov + residual @ residual.transpose(1, 2)
        cov = cov.new_zeros(len(merged), 3, 3).index_add_(0, ids, weight[:, :, None]*moments)
        # Preserve the reference quaternion, project the mixture onto its axes.
        q = torch.nn.functional.normalize(merged[dst, 3:7], dim=1)
        axes = torch.eye(3, device=q.device).expand(len(q), 3, 3)
        v = q[:, None, 1:].expand_as(axes)
        t = 2*torch.linalg.cross(v, axes)
        rt = axes+q[:, None, :1]*t+torch.linalg.cross(v, t)
        merged[dst, 7:10] = ((rt @ cov[dst])*rt).sum(2).clamp_min(1e-10).sqrt()
    return merged, inv, len(dst)


@torch.inference_mode()
def build(data, base, src, out):
    start = perf_counter()
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((base/'protocol.json').read_text())
    info = json.loads((src/'merge.json').read_text())
    p = torch.load(src/'world.pt', weights_only=True, map_location='cuda')
    depth = torch.load(src/'depth.pt', weights_only=True, map_location='cuda')
    keys = [n for g in plan['submaps'] for n in g['keys']]
    views = gpu(np.linalg.inv(read_fast_cameras(data, keys)[0])).reshape(-1, 4, 4, 4)
    k = gpu(np.load(base/'submap-000/scene.npz')['intrinsics'][0])
    counts = info['by_source']
    assert len(counts) < 128 and sum(counts) == len(p)
    conf = torch.cat([visible(b[:, :3], v, k, z) for b, v, z in
                      zip(p.split(counts), views, depth, strict=True)])
    source = torch.repeat_interleave(torch.arange(len(counts), device=p.device),
                                     torch.tensor(counts, device=p.device))
    # Sort in spatial tiles so GPU memory is bounded and render culling is possible.
    grid = (p[:, :3]/.03).floor().long()
    grid -= grid.amin(0)
    assert int(grid.max()) < 2**18
    tile = grid//32
    sub = grid%32
    code = (((tile[:, 0]*8192+tile[:, 1])*8192+tile[:, 2])*32768+
            (sub[:, 0]*32+sub[:, 1])*32+sub[:, 2])
    del tile, sub, grid
    code, order = code.sort()
    inv = torch.empty(len(p), device=p.device, dtype=torch.int32)
    offset = groups = 0
    result = []
    left = 0
    while left < len(p):
        end = min(left+750000, len(p))
        if end < len(p):
            end = int(torch.searchsorted(code, code[end-1], right=True))
        idx = order[left:end]
        m, mapping, n = associate(p[idx], source[idx], code[left:end]-code[left], conf[idx])
        inv[idx] = (mapping+offset).int()
        groups += n
        offset += len(m)
        result.append(m.cpu())
        left = end
    merged = torch.cat(result)
    assert torch.isfinite(merged).all() and int(inv.min()) == 0 and int(inv.max()) == len(merged)-1
    info.update(gaussians=len(merged), merge_s=perf_counter()-start, associations=groups,
                before=len(p), voxel_m=.03)
    print('surface', groups, len(merged), info['merge_s'], flush=True)
    torch.save(merged, out/'world.pt')
    torch.save(inv.cpu(), out/'membership.pt')
    info['build_wall_s'] = perf_counter()-start
    save(out/'merge.json', info)


if __name__ == '__main__':
    build(*map(Path, sys.argv[1:]))
