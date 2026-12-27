"""E085. Fresh layout combinations, two retention levels, strong arrival controls."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics

from exposure_test import read, render
from controlled import build, write


@torch.no_grad()
def main(root, out):
    start = perf_counter()
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    scene, ids, views, k, train, test, data = read(root)
    old = torch.load(out.parent / 'E081/plans.pt', weights_only=True, map_location='cuda')
    offsets, prob = old['offsets'], old['prob']
    lp = LPIPS().cuda().eval()
    build(scene, ids, views, k, train[:1], prob, offsets, 'exact')
    dummy = render(scene, views[train[0]], k)[0].permute(2, 0, 1)
    ImageMetrics(lp).add([(dummy, dummy)])
    timings, masks, rows = {}, {}, []
    for ratio in (.5, .75):
        for mode in ('multi_cap', 'isolated_move', 'frozen_move', 'independent_move',
                     'arrival_cap', 'exact'):
            torch.cuda.synchronize()
            t0 = perf_counter()
            keep, cert = build(scene, ids, views, k, train[::12], prob, offsets, mode, ratio)
            packed = {key: val[keep] for key, val in scene.items()}
            torch.cuda.synchronize()
            build_s = perf_counter() - t0
            metrics = ImageMetrics(lp)
            t = perf_counter()
            for name in test:
                rgb = render(packed, views[name], k)[0]
                with Image.open(data / 'images' / name) as image:
                    gt = torch.tensor(np.array(image.convert('RGB')), device='cuda')
                metrics.add([(rgb.permute(2, 0, 1), gt.permute(2, 0, 1))])
            values = metrics.per_view_scores()
            torch.cuda.synchronize()
            end = perf_counter()
            if mode == 'exact':
                assert torch.equal(keep, old['plans'][ratio]['exact'])
            masks[ratio, mode] = keep
            timings[f'{ratio}_{mode}'] = dict(
                train=len(train), calibration=len(train[::12]), tests=len(test), count=int(keep.sum()),
                build_s=build_s, test_s=end-t, wall_s=end-t0, certificate=cert,
                **{m: float(val.mean()) for m, val in values.items()})
            for i, name in enumerate(test):
                rows.append(dict(ratio=ratio, method=mode, image=name,
                                 **{m: float(val[i]) for m, val in values.items()}))
            print(ratio, mode, end-t0, flush=True)
    torch.save(masks, out / 'masks.pt')
    write(out / 'rgb.csv', rows)

    gen = torch.Generator().manual_seed(850199)
    states = torch.multinomial(prob.cpu(), 8, replacement=True, generator=gen).T.cuda()
    t = perf_counter()
    rows = []
    for j, z in enumerate(states):
        offset = offsets[torch.arange(len(z), device=z.device), z]
        pert = torch.nn.functional.normalize(torch.randn(len(z), 3, generator=gen).cuda(), dim=1)
        for noise in (0, .15):
            dist = offset + noise * pert * (z > 0)[:, None]
            posed = dict(scene, means=scene['means'] + dist[ids])
            for name in test:
                ref = render(posed, views[name], k)[0]
                orig = render(scene, views[name], k)[0]
                roi = (orig.float() - ref).abs().amax(2) >= 15
                area = int(roi.sum())
                for (ratio, mode), mask in masks.items():
                    pred = render(posed, views[name], k, mask)[0]
                    err = ((pred.float() - ref) / 255).square().mean(2)
                    rows.append(dict(run=j, noise=noise, image=name, method=mode, ratio=ratio,
                                     pixels=area, sse=float(err[roi].sum()), scene=float(err.mean())))
        print('tested', j, flush=True)
    write(out / 'metrics.csv', rows)
    report = dict(methods=timings, states=states.tolist(), edit_s=perf_counter()-t, wall_s=perf_counter()-start)
    (out / 'summary.json').write_text(json.dumps(report, indent=2))
    print('done', report['wall_s'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
