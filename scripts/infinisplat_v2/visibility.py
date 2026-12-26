"""Source-aware rendering of deduplicated world Gaussians."""
import numpy as np
import torch
from lidar_merge import render_depth
from merge_fast import gpu
from run import read_fast_cameras


def pose_coordinate(cameras, target):
    # Interpolate along the nearest keyframe segment in position + orientation space.
    def embed(t):
        return np.concatenate([t[..., :3, 3], t[..., :3, :3].reshape(*t.shape[:-2], 9)*.9], -1)
    ref = embed(cameras)
    v = np.diff(ref, axis=0)
    d = embed(target)-ref[:-1]
    t = np.clip((v*d).sum(1)/((v*v).sum(1)+1e-12), 0, 1)
    cost = np.linalg.norm(d-v*t[:, None], axis=1)
    j = cost.argmin()
    return j+t[j]


def opacity(a, weight):
    return -torch.expm1(torch.log1p(-a.clamp(0, 1-1e-7))*weight)


def selector(p, info, data, plan, src, mode, k):
    assert mode in ('blend', 'visible', 'pose', 'unmerged')
    key_poses = read_fast_cameras(data, plan['keyframes'])[0]
    if mode == 'unmerged':
        ids = torch.arange(len(p), dtype=torch.int32, device=p.device)
    else:
        ids = torch.load(src/'membership.pt', weights_only=True, map_location='cuda')
    blocks = list(ids.split(info['by_source']))
    # No two points in a single source may have been collapsed.
    for block in blocks:
        assert len(block.unique()) == len(block)
    assert int(ids.max()) < len(p)
    order = {n: j for j, n in enumerate((data/'frames.txt').read_text().splitlines())}
    if mode != 'pose':
        coord = iter([order[n]/4 for g in plan['submaps'] for n in g['tests']])
    assert all(g['keys'] == plan['keyframes'][3*i:3*i+4] for i, g in enumerate(plan['submaps']))
    intrinsic = gpu(k)[None]
    marks = torch.zeros(len(p), dtype=torch.bool, device=p.device)

    def select(i, target):
        position = pose_coordinate(key_poses, target) if mode == 'pose' else next(coord)
        index = np.clip((position-1.5)/3, 0., len(blocks)-1.)
        primary = int(np.ceil(index-.5))
        weight = abs(index-primary)
        secondary = primary + (1 if index > primary else -1)
        a = blocks[primary]
        main = p[a]
        if weight < 1e-6:
            return main
        b = blocks[secondary]
        marks[a] = True
        other = p[b[~marks[b]]]
        marks[a] = False
        marks[b] = True
        shared = marks[a]
        marks[b] = False
        if mode in ('blend', 'unmerged'):
            wa, wb = 1-weight, weight
        else:
            # The test pose supplies only a virtual camera. Predict visibility from
            # the dominant reconstruction, without looking at held-out pixels.
            view = gpu(np.linalg.inv(target))[None]
            near = plan['near_plane']*info['meters_per_unit'][primary]
            z, alpha = render_depth(main, view, intrinsic, (518, 322), near)
            q = torch.cat([main[:, :3], other[:, :3]]) @ view[0, :3, :3].T + view[0, :3, 3]
            d = q[:, 2]
            u, v = ((q @ intrinsic[0].T)[:, :2]/d[:, None]).unbind(1)
            x, y = u.long().clamp(0, 517), v.long().clamp(0, 321)
            ref, cover = z[0, y, x], alpha[0, y, x]
            agree = 1/(1+((ref-d)/(.07+.04*ref))**2)
            reliable = ((cover-.65)/.30).clamp(0, 1)
            # Keep dominant surfaces opaque at conflicts. Admit the second
            # surface at missing pixels, suppress it at inconsistent depths.
            wa = 1-weight*agree[:len(main)]*reliable[:len(main)]
            wb = (weight*agree*reliable + (1-reliable)*min(1., 3*weight))[len(main):]
        main[:, 10] = torch.where(shared, main[:, 10], opacity(main[:, 10], wa))
        other[:, 10] = opacity(other[:, 10], wb)
        return torch.cat([main, other])
    return select
