"""Isolate within-instance selection at fixed background and per-ID counts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from controlled import write
from rearrangement_tum import clock, edited_rows, load_cloud, models, observed


@torch.no_grad()
def main(root, source, out):
    start = clock()
    torch.set_num_threads(2)
    data = root/'datasets/tum/E226'
    protocol = json.loads((data/'protocol.json').read_text())
    info = json.loads((source/'summary.json').read_text())
    train = set((data/'train.txt').read_text().splitlines())
    assert set(info['calibration']) <= train
    assert info['test'] == (data/'test.txt').read_text().splitlines()
    assert not train.intersection(info['test'])
    scene, degree = load_cloud(root/'FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply')
    _, _, k, views = models(data)
    labels = torch.as_tensor(np.load(source/'labels.npy'), dtype=torch.long, device='cuda')
    bits = [1 << i for i in range(len(info['offsets_m']))]
    assignment = labels.new_tensor([0, *bits])[labels]
    offsets = scene['means'].new_zeros((sum(bits)+1, 3))
    offsets[bits] = offsets.new_tensor(info['offsets_m'])
    base, known = observed(scene, data, info['calibration'], views, k, degree, assignment, protocol)
    frozen = torch.load(source/'masks.pt', map_location='cuda', weights_only=True)
    original = frozen['components']
    matched = original & (labels == 0)
    counts = {}
    for label in range(1, len(bits)+1):
        candidates = (labels == label).nonzero().flatten()
        count = int(original[candidates].sum())
        top = base[candidates].topk(count).indices
        matched[candidates[top]] = True
        counts[label] = [count, int(frozen['stationary'][candidates].sum())]
    assert torch.equal(torch.bincount(labels[matched]), torch.bincount(labels[original]))
    assert torch.equal(matched[labels == 0], original[labels == 0])
    assert base[~matched].sum() <= base[~original].sum()+1e-4
    masks = dict(components=original, matched=matched)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(matched.cpu(), out/'matched.pt')
    edit_start = clock()
    rows = edited_rows(scene, views, k, degree, info['test'], assignment, known, masks,
                       info['heldout'], offsets, bits)
    write(out/'edits.csv', rows)
    report = dict(counts_components_stationary=counts, changed=int((original & ~matched).sum()),
                  sensor_confirmed=int(known.sum()), prepare_s=edit_start-start,
                  edit_s=clock()-edit_start, wall_s=clock()-start)
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.root, args.source, args.output)
