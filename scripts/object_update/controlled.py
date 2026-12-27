"""E084. Matched budgets, control scores and ablation of both risk terms."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics

from exposure_test import read, render, rays
from marginal import prefix
from placement import categorical, placement_scene
from edit_budget import constrained


def build(scene, ids, views, k, calib, prob, offsets, mode, ratio=.5):
    virtual, base, state = placement_scene(scene, ids, offsets, prob)
    upper = torch.zeros_like(scene['opacities'])
    score = torch.zeros_like(upper)
    for t, name in enumerate(calib):
        _, meta = render(virtual, views[name], k)
        r, idx, a = rays(meta, t % 16)
        index = base[idx]
        obj, s = ids[index], state[idx]
        primary = s == 0
        key = (r * len(prob) + obj) * prob.shape[1] + s
        order = key.argsort(stable=True)
        own = torch.empty_like(a)
        log_t = torch.log1p(-a)
        own[order] = prefix(log_t[order], key[order])
        isolated = (a * own.exp()).square()
        upper.index_add_(0, index, isolated * primary)
        if mode == 'multi_cap':
            v = isolated * prob[obj, s]
        elif mode == 'isolated_move':
            v = isolated * prob[obj, s] * ~primary
        elif mode == 'frozen_move':
            # Move one item at a time. All other items stay in their initial poses.
            group = r * len(prob) + obj
            by_object = group.argsort(stable=True)
            own_old = torch.empty_like(a)
            own_old[by_object] = prefix((log_t * primary)[by_object], group[by_object])
            trans = (prefix(log_t * primary, r) - own_old + own).clamp_max(0)
            v = (a * trans.exp()).square() * prob[obj, s] * ~primary
        elif mode == 'independent_move':
            v = categorical(r, obj, s, a, prob, 2, independent=True) * ~primary
        else:
            if mode not in {'arrival_cap', 'original_cap', 'energy_cap', 'exact', 'uncapped'}:
                raise ValueError(mode)
            v = categorical(r, obj, s, a, prob, 2)
            if mode == 'arrival_cap':
                v = v * ~primary
            elif mode != 'energy_cap':
                w0 = a * prefix(log_t * primary, r).exp() * primary
                m = categorical(r, obj, s, a, prob, 1)
                v = (v - 2 * m * w0 + prob[obj, s] * w0.square()).clamp_min(0)
                if mode == 'original_cap':
                    v = v * primary
        score.index_add_(0, index, v)

    count = int(len(ids) * ratio)
    if mode == 'uncapped':
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[score.topk(count).indices] = True
        return mask, {'cost': float(upper[~mask].double().sum() / upper.double().sum())}
    return constrained(upper, score, count)


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main(root, out):
    start = perf_counter()
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    prev = out.parent / 'E081'
    scene, ids, views, k, train, test, data = read(root)
    old = torch.load(prev / 'plans.pt', weights_only=True, map_location='cuda')
    offsets, prob = old['offsets'], old['prob']
    # No layout state or evaluation ROI is used to construct the masks.
    lp = LPIPS().cuda().eval()
    build(scene, ids, views, k, train[:1], prob, offsets, 'exact')
    dummy = render(scene, views[train[0]], k)[0].permute(2, 0, 1)
    ImageMetrics(lp).add([(dummy, dummy)])
    timings, masks, rows = {}, {}, []
    for mode in ('multi_cap', 'energy_cap', 'original_cap', 'arrival_cap', 'uncapped', 'exact'):
        torch.cuda.synchronize()
        t0 = perf_counter()
        keep, cert = build(scene, ids, views, k, train[::12], prob, offsets, mode)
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
        masks[mode] = keep
        timings[mode] = dict(train=len(train), calibration=len(train[::12]), tests=len(test),
                             build_s=build_s, test_s=end-t, wall_s=end-t0, count=int(keep.sum()),
                             certificate=cert, **{m: float(val.mean()) for m, val in values.items()})
        for i, name in enumerate(test):
            rows.append(dict(method=mode, image=name, **{m: float(val[i]) for m, val in values.items()}))
        print(mode, timings[mode], flush=True)
    assert torch.equal(masks['exact'], old['plans'][.5]['exact'])
    torch.save(masks, out / 'masks.pt')
    write(out / 'rgb.csv', rows)

    states = json.loads((prev / 'summary.json').read_text())['states']
    rows = []
    t = perf_counter()
    for j, state in enumerate(states):
        z = torch.tensor(state, device=ids.device)
        posed = dict(scene, means=scene['means'] + offsets[ids, z[ids]])
        for name in test:
            ref = render(posed, views[name], k)[0]
            orig = render(scene, views[name], k)[0]
            roi = (orig.float() - ref).abs().amax(2) >= 15
            area = int(roi.sum())
            for mode, mask in masks.items():
                pred = render(posed, views[name], k, mask)[0]
                err = ((pred.float() - ref) / 255).square().mean(2)
                rows.append(dict(run=j, image=name, method=mode, pixels=area,
                                 sse=float(err[roi].sum()), scene=float(err.mean())))
    write(out / 'metrics.csv', rows)
    report = dict(methods=timings, edit_s=perf_counter()-t, wall_s=perf_counter()-start)
    (out / 'summary.json').write_text(json.dumps(report, indent=2))
    print('done', report['wall_s'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
