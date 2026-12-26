"""Render a static surface map, or use source provenance to gate occlusion."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from eval_world import evaluate
from merge_fast import gpu, save
from run import read_fast_cameras


def frustum(p, k, wh):
    # Conservative spatial culling only. All sources participate, including revisits.
    w, h = wh
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    planes = gpu([[fx, 0, cx+24], [-fx, 0, w-cx+24], [0, fy, cy+24],
                  [0, -fy, h-cy+24], [0, 0, 1]])
    planes = torch.nn.functional.normalize(planes, dim=1)
    size = 128
    limit = len(p)//size*size
    xyz = p[:limit, :3].reshape(-1, size, 3)
    radius = p[:limit, 7:10].reshape(-1, size, 3).amax(2, keepdim=True)*6
    lo, hi = (xyz-radius).amin(1), (xyz+radius).amax(1)
    center, extent = (hi+lo)*.5, (hi-lo)*.5
    cells = p[:limit].view(-1, size, 14)

    def select(i, target):
        axis = gpu(target[:3, :3]) @ planes.T
        keep = (((center-gpu(target[:3, 3])) @ axis + extent @ axis.abs()) >= 0).all(1)
        return torch.cat([cells[keep].reshape(-1, 14), p[limit:]])
    return select


@torch.inference_mode()
def main(data, base, src, out, mode):
    start = perf_counter()
    torch.set_num_threads(2)
    plan = json.loads((base/'protocol.json').read_text())
    wh = json.loads((base/'summary.json').read_text())['processed_wh']
    info = json.loads((src/'merge.json').read_text())
    p = torch.load(src/'world.pt', weights_only=True, map_location='cuda')
    k = np.load(base/'submap-000/scene.npz')['intrinsics'][0]
    out.mkdir(parents=True, exist_ok=True)
    if mode == 'global':
        select = frustum(p, k, wh)
    else:
        from visibility import selector
        select = selector(p, info, data, plan, src, mode, k)
    torch.cuda.synchronize()
    info['merge_s'] = perf_counter()-start
    save(out/'render_config.json', dict(mode=mode, setup_s=info['merge_s']))
    evaluate(data, base, out, None, info, plan, wh, start, select)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
