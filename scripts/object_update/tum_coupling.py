"""Guard joint optical-depth prefixes while exchanging foreground Gaussians."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from controlled import write
from marginal import prefix
from rearrangement_deficit import Coverage
from rearrangement_shift import pose
from rearrangement_tum import clock, edited_rows, load_cloud, models, observed, score_original, stack_for
from tum_allocate import ForegroundBudget, optimize, train_profiles


def mixed_prefix(stack, reference, proposed, locked, use_reserve=False):
    """Protect the reference crossing under simultaneous deletions, ignoring additions."""
    before, step = stack.blend(0, reference)
    depth, anchor = stack.crossing(before, step, -math.log(2.))
    through_hit = (step < 0) & (stack.depth <= depth[stack.ray]) & (anchor[stack.ray] >= 0)
    active = stack.gaussian[through_hit]
    row = stack.ray[through_hit]
    layer = stack.bits[through_hit]
    tau = -step[through_hit].double()
    first = layer.new_full(depth.shape, torch.iinfo(layer.dtype).max)
    last = layer.new_zeros(depth.shape)
    first.scatter_reduce_(0, row, layer, reduce='amin')
    last.scatter_reduce_(0, row, layer, reduce='amax')
    mixed = (first < last)
    if use_reserve:
        # The smallest contributors may collectively spend at most the slack
        # above the half-alpha crossing. A veto from any training ray wins.
        slack = tau.new_zeros(depth.shape).index_add_(0, row, tau) - math.log(2.)
        movable = ((layer > 0) & mixed[row]).nonzero().flatten()
        by_weight = movable[tau[movable].argsort(stable=True)]
        order = by_weight[row[by_weight].argsort(stable=True)]
        order_rows = row[order]
        spent = prefix(tau[order], order_rows).double() + tau[order]
        veto = spent + 1e-6 >= slack[order_rows]
        locked[active[order[veto]]] = True
        at_risk = torch.zeros_like(mixed)
        at_risk[order_rows[veto]] = True
    else:
        remaining = tau.new_zeros(depth.shape).index_add_(0, row, tau*proposed[active])
        at_risk = mixed & (remaining <= math.log(2.)+1e-6)
        lost = ~proposed[active] & at_risk[row]
        locked[active[lost]] = True
    return torch.stack((mixed.sum(), (mixed & (first == 0)).sum(), at_risk.sum()))


def training_stacks(scene, views, k, degree, names, assignment, bits, phases):
    """Use the original pose and independently displaced objects on training cameras."""
    rng = np.random.default_rng(23400)
    for index, name in enumerate(names):
        for sample in range(phases or 1):
            angles = rng.uniform(-np.pi, np.pi, len(bits))
            radii = rng.uniform(.2, .45, len(bits))
            offsets = scene['means'].new_zeros((sum(bits)+1, 3))
            offsets[bits, :2] = offsets.new_tensor(radii[:, None]*np.column_stack((np.cos(angles), np.sin(angles))))
            shifted = pose(scene, assignment, sum(bits), offsets)
            for variant, layout in enumerate((scene, shifted)):
                stack = stack_for(layout, views[name], k, degree, (index+sample)%16, assignment)
                yield variant, stack


def hazards(stacks, reference, proposal, use_reserve):
    locked = torch.zeros_like(reference)
    counts = torch.zeros((2, 3), dtype=torch.long, device=reference.device)
    for variant, stack in stacks:
        counts[variant] += mixed_prefix(stack, reference, proposal, locked, use_reserve)
    return locked, counts.tolist()


def guarded_exchange(reference, eligible, energy, limit, coverage):
    """Exchange only eligible indices while keeping every protected reference index."""
    eligible_labels = eligible.long()
    if not (reference & eligible).any():
        return reference.clone(), [float(coverage.loss(reference))]
    budget = ForegroundBudget(eligible_labels, reference, energy, limit, fixed=False)
    return optimize(coverage, budget, reference)


def additive_trial(stacks, known, reference, proposal, labels, energy):
    """Compare three monotone extensions at the same incremental foreground cost."""
    start = clock()
    union = reference | proposal
    count = int((union & ~reference).sum())
    candidates = (labels > 0) & ~reference
    assert 0 < count <= int(candidates.sum())
    union_s = clock()-start
    start = clock()
    visible = reference.clone()
    visible[energy.masked_fill(~candidates, -torch.inf).topk(count).indices] = True
    energy_s = clock()-start
    start = clock()
    # Use the whole ordered stack through the full map's tolerance band.
    # Other objects and background already explain part of each target.
    groups = {1: [], 2: []}
    for _, stack in stacks:
        depth, anchor = stack.arrival(0)
        retained, _ = stack.arrival(0, reference)
        valid = (anchor >= 0) & known[anchor] & (retained > depth*1.05)
        for key, fg in ((1, False), (2, True)):
            select = valid & ((labels[anchor] > 0) == fg)
            rows = select.nonzero().flatten()
            if len(rows):
                active = select[stack.ray] & (stack.depth <= depth[stack.ray]*1.05)
                groups[key].append((stack.gaussian[active], torch.searchsorted(rows, stack.ray[active]),
                                    -stack.log_trans[active], len(rows)))
    coverage = Coverage(groups, len(reference), {1: math.log(2.), 2: math.log(2.)})
    keep = reference.clone()
    trace = [float(coverage.loss(keep))]
    for _ in range(count):
        gain = coverage.marginal(keep).masked_fill(~candidates | keep, -torch.inf)
        chosen = torch.where(gain.max() > 0, gain.argmax(),
                             energy.masked_fill(~candidates | keep, -torch.inf).argmax())
        keep[chosen] = True
    trace.append(float(coverage.loss(keep)))
    stats = dict(added=count, union_s=union_s, energy_s=energy_s, selection_s=clock()-start,
                 constraints=len(coverage.weights), losses=trace)
    for mask in (keep, visible, union):
        assert mask[reference].all() and mask.sum() == union.sum()
        assert torch.equal(mask[labels == 0], reference[labels == 0])
    return dict(union=union, energy=visible, coupled=keep), stats


@torch.no_grad()
def main(root, out, phases, additive, paired):
    begin = clock()
    torch.set_num_threads(2)
    runs = root/'ObjectUpdate/runs'
    source = runs/'E230'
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
    proposal = torch.load(runs/'E232/masks.pt', map_location='cuda', weights_only=True)['adaptive']
    read_s = clock()-begin
    base, known = observed(scene, data, calib, views, k, degree, assignment, protocol)
    assert int(known.sum()) == info['sensor_confirmed']
    energy = base.double()
    limit = 1.1*energy[~frozen['static']].sum()
    stacks = training_stacks(scene, views, k, degree, calib, assignment, bits, phases)
    masks = dict(stationary=reference, adaptive=proposal)
    baseline = 'stationary'
    if paired:
        # Reuse the exact stationary extension and re-anchor the same rule
        # on the previous adaptive map, at the same total count.
        previous = torch.load(runs/'E236/masks.pt', map_location='cuda', weights_only=True)
        assert all(torch.equal(mask, previous[key]) for key, mask in masks.items())
        baseline = 'adaptive'
        prepare_s = clock()-begin
        additions, selection = additive_trial(stacks, known, proposal, reference, labels, energy)
        assert torch.equal(additions['union'], previous['union'])
        masks = dict(adaptive=proposal, union=previous['union'], coupled=previous['coupled'],
                     anchored=additions['coupled'])
    elif additive:
        prepare_s = clock()-begin
        additions, selection = additive_trial(stacks, known, reference, proposal, labels, energy)
        masks.update(additions)
    else:
        coverage = train_profiles(scene, views, k, degree, calib, assignment, known, bits)
        prepare_s = clock()-begin
        locked, stats = hazards(stacks, reference, proposal, phases > 0)
        assert not (locked & ~reference).any()
        guard_s = clock()-begin-prepare_s
        eligible = ((labels > 0) if phases else (reference ^ proposal)) & ~locked
        keep, losses = guarded_exchange(reference, eligible, energy, limit, coverage)
        assert torch.equal(keep[labels == 0], reference[labels == 0])
        assert keep.sum() == reference.sum() and energy[~keep].sum() <= limit
        assert keep[locked].all() and not ((keep ^ reference) & ~eligible).any()
        masks['coupled'] = keep
        selection = dict(reserve_phases=phases, locked=int(locked.sum()), swaps=int((keep & ~reference).sum()),
                         mixed_bg_risk=stats, losses=losses, guard_s=guard_s,
                         selection_s=clock()-begin-prepare_s-guard_s)
    print('selection', selection, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    torch.save({key: mask.cpu() for key, mask in masks.items()}, out/'masks.pt')
    original = score_original(scene, data, info['test'], views, k, degree, masks, protocol)
    print('original', original, flush=True)
    report = dict(baseline=baseline, read_s=read_s, prepare_s=prepare_s, selection=selection, original=original,
                  calibration=calib, test=info['test'], heldout=info['heldout'], edits={})
    for run in ('E232', 'E233'):
        protocol = json.loads((runs/run/'summary.json').read_text())
        assert all(protocol[key] == info[key] for key in ('test','calibration','heldout'))
        offsets = scene['means'].new_zeros((sum(bits)+1, 3))
        offsets[bits] = offsets.new_tensor(protocol['offsets_m'])
        start = clock()
        rows = edited_rows(scene, views, k, degree, info['test'], assignment, known, masks,
                           info['heldout'], offsets, bits, baseline=baseline,
                           translations_only=run == 'E233', audit_depth=True,
                           secondary=reference if paired else None)
        write(out/f'{run}.csv', rows)
        report['edits'][run] = dict(wall_s=clock()-start, offsets_m=protocol['offsets_m'])
        print('evaluated', run, report['edits'][run]['wall_s'], flush=True)
    report['wall_s'] = clock()-begin
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--reserve-phases', type=int, choices=range(1, 17), default=0)
    mode.add_argument('--additive', action='store_true')
    mode.add_argument('--paired', action='store_true')
    args = parser.parse_args()
    main(args.root, args.output, args.reserve_phases, args.additive, args.paired)
