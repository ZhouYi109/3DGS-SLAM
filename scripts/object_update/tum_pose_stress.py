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
def run(root, out, experiments):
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
    offsets = np.asarray(json.loads((runs/'E242/summary.json').read_text())['fresh']['offsets'])
    samples = pose_samples(scene, views, info['test'], assignment, bits, 1, seed=25301, base_shift=offsets)
    prepare = clock()-start
    rows = evaluate(scene, variants, ref, baseline, assignment, known, info, None, 'fresh', views,
                    k, degree, candidate_masks=masks, pose_overrides=samples)
    score_s = clock()-start-prepare
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for row in rows:
        total = counts[row['method']][row['region']]
        for key in ('rays', 'ref_hits', 'hits', 'e239_hits', 'worse', 'early_worse', 'lost'):
            total[key] += row[key]
        total['max_excess_mm'] = max(total['max_excess_mm'], row['max_excess_mm'])
    for method, regions in counts.items():
        for region, total in regions.items():
            assert total['rays'] == counts['E239'][region]['rays']
            assert total['e239_hits'] == counts['E239'][region]['hits']
    out.mkdir(parents=True, exist_ok=False)
    write(out/'stress.csv', rows)
    report = dict(prepare_s=prepare, test_s=score_s, seed=25301, test=info['test'],
                  heldout=info['heldout'], results=counts, wall_s=clock()-start)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('experiments', nargs='+')
    args = parser.parse_args()
    run(args.root, args.output, args.experiments)
