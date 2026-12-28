"""Evaluate saved maps on unseen joint perturbations of the third TUM layout."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from controlled import write
from rearrangement_tum import clock, load_cloud, models, observed
from tum_replace import pose_samples
from tum_surface_fit import evaluate


@torch.no_grad()
def run(root, out, experiments, seed, control, matched):
    start = clock()
    torch.set_num_threads(2)
    runs, data = root/'ObjectUpdate/runs', root/'datasets/tum/E226'
    info = json.loads((runs/'E230/summary.json').read_text())
    protocol = json.loads((data/'protocol.json').read_text())
    scene, degree = load_cloud(root/'FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply')
    _, _, k, views = models(data)
    labels = torch.as_tensor(np.load(runs/'E230/labels.npy'), dtype=torch.long, device='cuda')
    bits = [1 << i for i in range(int(labels.max()))]
    assignment = labels.new_tensor([0, *bits])[labels]
    _, known = observed(scene, data, info['calibration'], views, k, degree, assignment, protocol)
    assert int(known.sum()) == info['sensor_confirmed']
    controls = torch.load(runs/'E239/masks.pt', map_location='cuda', weights_only=True)
    ref, baseline = controls['adaptive'], controls['extended']
    variants = dict(E239=scene)
    masks = dict(E239=baseline)
    addition_lists = {}
    for name in experiments:
        saved = torch.load(runs/name/'maps.pt', map_location='cuda', weights_only=True)
        ids = saved['indices']
        assert len(ids.unique()) == 46388 and saved['degree'] == degree
        mask = torch.zeros_like(ref)
        mask[ids] = True
        assert torch.equal(mask[labels == 0], ref[labels == 0])
        cloud = {key: v.clone() for key, v in scene.items()}
        for key, value in saved['maps']['joint'].items():
            assert torch.isfinite(value).all()
            cloud[key][ids] = value
            assert torch.equal(cloud[key][labels == 0], scene[key][labels == 0])
        masks[name], variants[name] = mask, cloud
        if name in matched:
            assert len(saved['add']) == len(saved['drop']) == len(saved['receive']) == 234
            updated = ref.clone()
            updated[saved['drop']] = False
            updated[saved['add']] = True
            assert torch.equal(updated, mask)
            addition_lists[name] = saved['add']
    if matched:
        assert control in matched and set(matched) <= set(experiments)
        assert all(torch.equal(addition_lists[control], addition_lists[m]) for m in matched)
    offsets = np.asarray(json.loads((runs/'E242/summary.json').read_text())['fresh']['offsets'])
    samples = pose_samples(scene, views, info['test'], assignment, bits, 1, seed=seed, base_shift=offsets)
    prepare = clock()-start
    rows = evaluate(scene, variants, ref, baseline, assignment, known, info, None, 'fresh', views,
                    k, degree, candidate_masks=masks, pose_overrides=samples, compare_method=control)
    score_s = clock()-start-prepare
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for row in rows:
        total = counts[row['method']][row['region']]
        for key in ('rays', 'ref_hits', 'hits', 'e239_hits', 'worse', 'early_worse', 'lost'):
            total[key] += row[key]
        if control is not None:
            for key in ('new_against_control', 'repaired_against_control'):
                total[key] += row[key]
        total['max_excess_mm'] = max(total['max_excess_mm'], row['max_excess_mm'])
    for method, regions in counts.items():
        for region, total in regions.items():
            assert total['rays'] == counts['E239'][region]['rays']
            assert total['e239_hits'] == counts['E239'][region]['hits']
            if control is not None:
                assert total['worse'] == counts[control][region]['worse'] + (
                    total['new_against_control']-total['repaired_against_control'])
    out.mkdir(parents=True, exist_ok=False)
    write(out/'stress.csv', rows)
    report = dict(prepare_s=prepare, test_s=score_s, seed=seed, control=control, matched=matched, test=info['test'],
                  heldout=info['heldout'], results=counts, wall_s=clock()-start)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('experiments', nargs='+')
    parser.add_argument('--seed', type=int, default=25301)
    parser.add_argument('--control')
    parser.add_argument('--matched', nargs='+', default=[])
    args = parser.parse_args()
    run(args.root, args.output, args.experiments, args.seed, args.control, args.matched)
