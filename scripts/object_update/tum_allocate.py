"""Reallocate a frozen map's foreground budget under a static geometry constraint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from controlled import write
from rearrangement_deficit import Coverage, ITERATIONS
from rearrangement_envelope import COMPONENT_TARGETS, component_profiles
from rearrangement_tum import (
    clock, edited_rows, load_cloud, models, observed, score_original, stack_for,
)


def train_profiles(scene, views, k, degree, names, assignment, known, bits):
    groups = {key: [] for key in COMPONENT_TARGETS}
    for index, name in enumerate(names):
        stack = stack_for(scene, views[name], k, degree, index%16, assignment)
        for key, block in component_profiles(stack, known, bits).items():
            groups[key].append(block)
    return Coverage(groups, len(assignment), COMPONENT_TARGETS)


class ForegroundBudget:
    """Maximize marginal benefit at fixed count, with a common visibility loss cap."""

    def __init__(self, labels, reference, energy, limit, fixed):
        self.reference = reference
        self.indices = (labels > 0).nonzero().flatten()
        self.energy = energy[self.indices]
        self.min_energy = self.energy.sum() + energy[(labels == 0) & ~reference].sum() - limit
        self.count = int(reference[self.indices].sum())
        self.fixed = fixed
        if fixed:
            ids = labels[self.indices]
            groups = [(ids == label).nonzero().flatten() for label in ids.unique()]
            self.members = torch.nn.utils.rnn.pad_sequence(groups, batch_first=True, padding_value=-1)
            counts = torch.bincount(labels[reference], minlength=len(groups)+1)[1:]
            self.use = torch.arange(int(counts.max()), device=ids.device)[None, :] < counts[:, None]

    def choose(self, merit):
        if not self.fixed:
            return merit.topk(self.count, sorted=False).indices
        values = merit[self.members].masked_fill(self.members < 0, -torch.inf)
        ranks = values.topk(self.use.shape[1], dim=1).indices
        return self.members.gather(1, ranks)[self.use]

    def propose(self, score):
        benefit = score[self.indices].double()
        benefit = benefit / benefit.sum().clamp_min(1e-20)
        energy = self.energy / self.energy.sum()
        candidate = self.choose(benefit)
        if self.energy[candidate].sum() < self.min_energy:
            low, high = 0., 1.
            for _ in range(40):
                candidate = self.choose(benefit + high*energy)
                if self.energy[candidate].sum() >= self.min_energy:
                    break
                high *= 2
            else:
                raise RuntimeError('Infeasible foreground energy floor')
            for _ in range(22):
                mid = (low+high)/2
                trial = self.choose(benefit + mid*energy)
                if self.energy[trial].sum() >= self.min_energy:
                    candidate, high = trial, mid
                else:
                    low = mid
        result = self.reference.clone()
        result[self.indices] = False
        result[self.indices[candidate]] = True
        return result


def optimize(coverage, budget, initial):
    keep = initial
    trace = [float(coverage.loss(keep))]
    for _ in range(ITERATIONS):
        importance = coverage.marginal(keep)
        positive = importance[importance > 0]
        if not len(positive):
            break
        pivot = positive.quantile(.75)
        best, loss = keep, trace[-1]
        for trust in (.25, .8, 2.5):
            proposal = budget.propose(importance + keep*(trust*pivot))
            candidate_loss = float(coverage.loss(proposal))
            if candidate_loss < loss-1e-7:
                best, loss = proposal, candidate_loss
        if loss == trace[-1]:
            break
        keep = best
        trace.append(loss)
    return keep, trace


def verify_offsets(scene, views, k, degree, info, assignment, known, bits, frozen, out, seed):
    begin = clock()
    masks = torch.load(frozen/'masks.pt', map_location='cuda', weights_only=True)
    prior = json.loads((frozen/'summary.json').read_text())
    assert all(info[key] == prior[key] for key in ('test', 'heldout', 'calibration'))
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-np.pi, np.pi, len(bits))
    lengths = rng.uniform(.2, .45, len(bits))
    offsets = scene['means'].new_zeros((sum(bits)+1, 3))
    offsets[bits, :2] = offsets.new_tensor(lengths[:, None]*np.column_stack((np.cos(angles), np.sin(angles))))
    rows = edited_rows(scene, views, k, degree, info['test'], assignment, known, masks,
                       info['heldout'], offsets, bits, baseline='stationary', translations_only=True)
    out.mkdir(parents=True, exist_ok=False)
    write(out/'edits.csv', rows)
    report = dict(frozen=frozen.name, test=info['test'], calibration=info['calibration'],
                  heldout=info['heldout'], seed=seed, offsets_m=offsets[bits].tolist(),
                  counts=prior['counts'], replay_s=clock()-begin)
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')


@torch.no_grad()
def main(root, source, out, verify=None, seed=None):
    start = clock()
    torch.set_num_threads(2)
    data = root/'datasets/tum/E226'
    protocol = json.loads((data/'protocol.json').read_text())
    info = json.loads((source/'summary.json').read_text())
    train = (data/'train.txt').read_text().splitlines()
    calib = info['calibration']
    assert calib == train[::6] and info['test'] == (data/'test.txt').read_text().splitlines()
    assert not set(train).intersection(info['test'])
    scene, degree = load_cloud(root/'FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply')
    _, _, k, views = models(data)
    labels = torch.as_tensor(np.load(source/'labels.npy'), dtype=torch.long, device='cuda')
    bits = [1 << i for i in range(int(labels.max()))]
    assignment = labels.new_tensor([0, *bits])[labels]
    frozen = torch.load(source/'masks.pt', map_location='cuda', weights_only=True)
    reference = frozen['stationary']
    read_s = clock()-start
    base, known = observed(scene, data, calib, views, k, degree, assignment, protocol)
    assert int(known.sum()) == info['sensor_confirmed']
    if verify is not None:
        return verify_offsets(scene, views, k, degree, info, assignment, known, bits, verify, out, seed)
    energy = base.double()
    best_drop = energy[~frozen['static']].sum()
    coverage = train_profiles(scene, views, k, degree, calib, assignment, known, bits)
    prepare_s = clock()-start
    masks = {'stationary': reference}
    results = {}
    for method in ('fixed', 'adaptive'):
        begin = clock()
        budget = ForegroundBudget(labels, reference, energy, 1.1*best_drop, method == 'fixed')
        keep, trace = optimize(coverage, budget, reference)
        assert torch.equal(keep[labels == 0], reference[labels == 0])
        assert keep.sum() == reference.sum() and energy[~keep].sum() <= 1.1*best_drop
        if method == 'fixed':
            assert torch.equal(torch.bincount(labels[keep]), torch.bincount(labels[reference]))
        masks[method] = keep
        results[method] = dict(select_s=clock()-begin, loss=trace, swapped=int((keep & ~reference).sum()),
                               energy_ratio=float(energy[~keep].sum()/best_drop))
    counts = {key: torch.bincount(labels[mask], minlength=len(bits)+1).tolist() for key, mask in masks.items()}
    print('selection', results, counts, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    torch.save({key: mask.cpu() for key, mask in masks.items()}, out/'masks.pt')
    original = score_original(scene, data, info['test'], views, k, degree, masks, protocol)
    print('original', original, flush=True)
    offsets = scene['means'].new_zeros((sum(bits)+1, 3))
    offsets[bits] = offsets.new_tensor(info['offsets_m'])
    edit_start = clock()
    rows = edited_rows(scene, views, k, degree, info['test'], assignment, known, masks,
                       info['heldout'], offsets, bits, baseline='stationary')
    write(out/'edits.csv', rows)
    report = dict(source=source.name, counts=counts, calibration=calib, test=info['test'],
                  heldout=info['heldout'], offsets_m=info['offsets_m'], constraints=len(coverage.weights),
                  read_s=read_s, prepare_s=prepare_s, selection=results, original=original,
                  edit_s=clock()-edit_start, wall_s=clock()-start)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify', type=Path, help='Frozen allocation run for a new translation-only test')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    if (args.verify is None) != (args.seed is None):
        parser.error('Use --verify and --seed together')
    main(args.root, args.source, args.output, args.verify, args.seed)
