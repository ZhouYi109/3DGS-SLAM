"""Measure depth change magnitudes for locked fixed-count maps without reselection."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from rearrangement_shift import pose
from rearrangement_tum import clock, load_cloud, models, observed, stack_for


@torch.no_grad()
def run(root, output):
    start = clock()
    runs = root/'ObjectUpdate/runs'
    data = root/'datasets/tum/E226'
    cfg = json.loads((runs/'E230/summary.json').read_text())
    scene, degree = load_cloud(root/'FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply')
    _, _, k, views = models(data)
    labels = torch.as_tensor(np.load(runs/'E230/labels.npy'), dtype=torch.long, device='cuda')
    bits = [1 << i for i in range(int(labels.max()))]
    assignment = labels.new_tensor([0, *bits])[labels]
    _, known = observed(scene, data, cfg['calibration'], views, k, degree, assignment,
                        json.loads((data/'protocol.json').read_text()))
    assert int(known.sum()) == cfg['sensor_confirmed']

    def masks(id_):
        return torch.load(runs/id_/'masks.pt', map_location='cuda', weights_only=True)

    ref = masks('E237')['adaptive']
    candidates = {'E239': masks('E239')['extended'], 'E240': masks('E240')['exposure']}
    last = masks('E241')
    candidates['E241'] = last['exposure']
    report = dict(prepare_s=clock()-start)
    offsets = scene['means'].new_zeros((sum(bits)+1, 3))
    for name in ['removed', 'E232', 'E233', 'fresh']:
        begin = clock()
        if name == 'fresh':
            rng = np.random.default_rng(24200)
            angle = rng.uniform(-np.pi, np.pi, len(bits))
            radius = rng.uniform(.2, .45, len(bits))
            offsets[bits, :2] = offsets.new_tensor(radius[:, None]*np.stack((np.cos(angle), np.sin(angle)), 1))
        elif name != 'removed':
            offsets[bits] = offsets.new_tensor(json.loads((runs/name/'summary.json').read_text())['offsets_m'])
        scenes = {s: pose(scene, assignment, s, offsets) for s in cfg['heldout']}
        deltas = {key: [] for key in candidates}
        fg_hits = {key: 0 for key in [*candidates, 'E232', 'E237']}
        fg_rays = bg_rays = 0
        target = masks('E237')['anchored']
        for i, frame in enumerate(cfg['test']):
            if name == 'removed':
                stack = stack_for(scene, views[frame], k, degree, i % 16, assignment)
            for state in cfg['heldout']:
                deleted = state if name == 'removed' else 0
                if not deleted:
                    stack = stack_for(scenes[state], views[frame], k, degree, i % 16, assignment)
                truth, anchor = stack.arrival(deleted)
                bg = (anchor >= 0) & known[anchor] & (assignment[anchor] == 0)
                bg_rays += int(bg.sum())
                base, _ = stack.arrival(deleted, ref)
                if name == 'fresh':
                    fg = (anchor >= 0) & known[anchor] & ((assignment[anchor] & state) != 0)
                    fg_rays += int(fg.sum())
                    fg_hits['E232'] += int((fg & ((base-truth).abs()/truth <= .05)).sum())
                    e237, _ = stack.arrival(deleted, target)
                    fg_hits['E237'] += int((fg & ((e237-truth).abs()/truth <= .05)).sum())
                for key, keep in candidates.items():
                    pred, _ = stack.arrival(deleted, keep)
                    if name == 'fresh':
                        fg_hits[key] += int((fg & ((pred-truth).abs()/truth <= .05)).sum())
                    late = bg & (pred > base)
                    deltas[key].append(torch.stack([(pred-base)[late], (base/truth-1)[late],
                                                    (pred/truth-1)[late]], 1))
        stats = {}
        for key, rows in deltas.items():
            delta, prior, after = torch.cat(rows).cpu().numpy().T
            finite = np.isfinite(delta)
            q = np.percentile(delta[finite]*1000, [50, 95, 100]).tolist() if finite.any() else []
            stats[key] = dict(later=len(delta), missing=int((~finite).sum()), mm_p50_p95_max=q,
                              already_missed=int((prior > .05).sum()),
                              lost=int(((prior <= .05) & (after > .05)).sum()))
        report[name] = dict(results=stats, time_s=clock()-begin, offsets=offsets[bits].tolist(),
                            bg_rays=bg_rays, fg_rays=fg_rays, fg_hits=fg_hits if name == 'fresh' else {})
        print(name, stats, flush=True)
    report['wall_s'] = clock()-start
    output.mkdir(parents=True, exist_ok=False)
    (output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
