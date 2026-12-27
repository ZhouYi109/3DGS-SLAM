"""Jointly debit removals and credit additions on the same ordered training rays."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from controlled import write
from rearrangement_deficit import Coverage
from rearrangement_tum import clock, edited_rows, load_cloud, models, observed, score_original
from tum_coupling import training_stacks

HALF = math.log(2.)


def constraints(stack, removed, ref, target, assignment, known):
    """Protect background crossing depth and successful foreground 5% hits."""
    depth, anchor = stack.arrival(removed)
    prior, _ = stack.arrival(removed, ref)
    fg = assignment[anchor] > 0
    end = torch.where(fg, depth*1.05, prior)
    live = (anchor >= 0) & torch.isfinite(end)
    active = ((stack.bits & removed) == 0) & target[stack.gaussian]
    active &= live[stack.ray] & (stack.depth <= end[stack.ray])
    col, row = stack.gaussian[active], stack.ray[active]
    tau = -stack.log_trans[active].double()
    old = ref[col]
    prefix = tau.new_zeros(depth.shape).index_add_(0, row, tau*old)
    credit = tau.new_zeros(depth.shape).index_add_(0, row, tau*~old)
    # Rows that already miss the foreground tolerance on E237 cannot be
    # restored by pruning. They are still included in held-out evaluation.
    valid = live & (~fg | (prefix+credit > HALF))
    use = old & valid[row]
    mapping = valid.long().cumsum(0)-1
    group = fg.long() + 2*(~known[anchor]).long()
    added = ~old & valid[row]
    return (col[use], mapping[row[use]], tau[use], prefix[valid]-HALF, credit[valid],
            group[valid], col[added], mapping[row[added]], tau[added])


def gather(stacks, ref, target, assignment, known, cleared):
    blocks = []
    offset = 0
    for variant, stack in stacks:
        for state in ((0,) if variant else (0, cleared)):
            col, row, tau, slack, credit, group, g, r, val = constraints(
                stack, state, ref, target, assignment, known)
            blocks.append((col, row+offset, tau, slack, credit, group, g, r+offset, val))
            offset += len(slack)
    return tuple(torch.cat(xs) for xs in zip(*blocks))


def interior_prior(stacks, ref, target, assignment):
    """Measure exposure to background and residual transmission of each object alone."""
    risk = torch.zeros((3, len(ref)), dtype=torch.double, device=ref.device)
    for _, stack in stacks:
        _, anchor = stack.arrival(0)
        prior, _ = stack.arrival(0, ref)
        select = (stack.bits > 0) & target[stack.gaussian]
        g, r = stack.gaussian[select], stack.ray[select]
        tau = -stack.log_trans[select].double()
        key = r*(int(assignment.max())+1)+stack.bits[select]
        _, inv = key.unique(return_inverse=True)
        own = torch.zeros_like(tau).index_add_(0, inv, tau)
        residual = (tau-own[inv]).exp()
        exposed = ((anchor[r] < 0) | (assignment[anchor[r]] == 0)) & (stack.depth[select] <= prior[r])
        risk[0].index_add_(0, g, tau*exposed)
        risk[1].index_add_(0, g, tau*residual)
        risk[2].index_add_(0, g, tau*(residual >= .5))
    return risk


def extend(stacks, known, assignment, target, extra, pool=None):
    """Continue filling the foreground deficit beyond the frozen E237 proposal."""
    blocks = []
    for _, stack in stacks:
        depth, anchor = stack.arrival(0)
        retained, _ = stack.arrival(0, target)
        valid = (anchor >= 0) & known[anchor] & (assignment[anchor] > 0) & (retained > depth*1.05)
        rows = valid.nonzero().flatten()
        if len(rows):
            use = valid[stack.ray] & (stack.depth <= depth[stack.ray]*1.05)
            blocks.append((stack.gaussian[use], torch.searchsorted(rows, stack.ray[use]),
                           -stack.log_trans[use], len(rows)))
    cov = Coverage({1: blocks}, len(target), {1: HALF})
    keep = target.clone()
    sequence = []
    for _ in range(extra):
        score = cov.marginal(keep).masked_fill(keep | (assignment == 0), -torch.inf)
        if pool is not None:
            score.masked_fill_(~pool, -torch.inf)
        if score.max() <= 0:
            break
        chosen = score.argmax()
        keep[chosen] = True
        sequence.append(chosen)
    return keep, torch.stack(sequence) if sequence else assignment[:0]


def adaptive_exchange(block, ref, target, assignment, risk, sequence, isolated):
    """Accept only unseen-background donors and shrink both sides on conflicts."""
    col, row, tau, slack, _, group, plus_g, plus_r, plus_tau = block
    possible = ref & (assignment > 0) & (risk[0] == 0)
    if isolated:
        possible &= risk[2] == 0
    candidates = possible.nonzero().flatten()
    candidates = candidates[risk[1, candidates].argsort(stable=True)][:len(sequence)]
    selected = possible[col]
    g, r, val = col[selected], row[selected], tau[selected]
    # On the background rows require no exposure, including on unconfirmed
    # surfaces. For foreground only rows successful before exchange need
    # preservation. Recompute credits every time the proposals shrink.
    n = len(candidates)
    while n:
        add = torch.zeros_like(ref)
        add[sequence[:n]] = True
        drop = torch.zeros_like(ref)
        drop[candidates] = True
        debit = torch.zeros_like(slack).index_add_(0, r, val*drop[g])
        credit = torch.zeros_like(slack).index_add_(0, plus_r, plus_tau*add[plus_g])
        bad = (debit > 0) & ((group % 2 == 0) | ((slack > 0) & (debit >= slack+credit-1e-7)))
        if not bad.any():
            break
        veto = torch.zeros_like(ref)
        veto[g[bad[r]]] = True
        candidates = candidates[~veto[candidates]]
        assert len(candidates) < n
        n = len(candidates)
    keep = ref.clone()
    keep[candidates] = False
    keep[sequence[:n]] = True
    assert keep.sum() == ref.sum() and keep[~target].sum() == 0
    return keep, dict(available=int(possible.sum()), swaps=n, removed_background=0)


def solve(block, ref, target, assignment, energy, foreground_only, compensate=True, prior=None):
    """Order donors by individual risk, then debit the whole set on each ray."""
    col, row, tau, slack, credit, group = block[:6]
    allowed = ref & ((assignment > 0) if foreground_only else True)
    n = int((target & ~ref).sum())
    budget = slack + credit if compensate else slack
    # A foreground deficit in E232 is not an E232 constraint in the ablation.
    required = (group % 2 == 0) | (budget > 0)
    risk = required[row] & (tau >= budget[row]-1e-7)
    idx = col[risk]
    flags = group[row[risk]]
    counts = torch.bincount(4*idx+flags, minlength=4*len(ref)).reshape(-1, 4)
    exposure = torch.zeros_like(energy).index_add_(0, col, tau*(group[row] < 2))
    # Lexicographic ranking with an original-view visibility tie break.
    keys = [counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3], exposure, energy]
    if prior is not None:
        keys = [counts[:, 0]+counts[:, 2], prior[0], counts[:, 1]+counts[:, 3],
                prior[2], prior[1], energy]
    order = allowed.nonzero().flatten()
    for key in reversed(keys):
        order = order[key[order].argsort(stable=True)]
    # Avoid spending the same reserve twice. Recompute the debit on all
    # affected rows before accepting the final batch.
    shortlist = order[:min(len(order), 4*n)]
    rank = torch.full_like(ref, len(ref), dtype=torch.long)
    rank[shortlist] = torch.arange(len(shortlist), device=rank.device)
    active = rank[col] < len(shortlist)
    g, r, val = col[active], row[active], tau[active]
    drop = torch.zeros_like(ref)
    excluded = torch.zeros_like(ref)
    for _ in range(n+1):
        drop.zero_()
        available = shortlist[~excluded[shortlist]]
        assert len(available) >= n
        drop[available[:n]] = True
        debit = torch.zeros_like(slack).index_add_(0, r, val*drop[g])
        collision = required & (debit > 0) & (debit >= budget-1e-7)
        # Reject the last donor if previously safe individuals conflict.
        joint = collision[r] & drop[g] & (val < budget[r]-1e-7)
        if not joint.any():
            break
        veto = torch.full_like(slack, -1, dtype=torch.long)
        veto.scatter_reduce_(0, r[joint], rank[g[joint]], reduce='amax')
        reject = veto[veto >= 0].unique()
        if len(available)-len(reject) < n:
            break
        excluded[shortlist[reject]] = True
    keep = target & ~drop
    assert keep.sum() == ref.sum() and (keep & ~ref).sum() == n
    affected = debit > 0
    loss = affected & (debit >= slack+credit-1e-7)
    uncovered = affected & (debit >= slack-1e-7)
    def hist(mask):
        return torch.bincount(group[mask], minlength=4).tolist()
    return keep, dict(swaps=n, removed_background=int((drop & (assignment == 0)).sum()),
                      zero_bg_risk=int((allowed & (counts[:, 0] == 0)).sum()),
                      zero_supported_risk=int((allowed & (counts[:, :2].sum(1) == 0)).sum()),
                      rejected=int(excluded.sum()), affected=hist(affected),
                      before_credit=hist(uncovered), after_credit=hist(loss),
                      restored=hist(uncovered & ~loss), discarded_energy=float(energy[drop].sum()),
                      exposure=None if prior is None else prior[:, drop].sum(1).tolist())


@torch.no_grad()
def main(root, out, phases, interior, adaptive):
    start = clock()
    torch.set_num_threads(2)
    runs = root/'ObjectUpdate/runs'
    data = root/'datasets/tum/E226'
    protocol = json.loads((data/'protocol.json').read_text())
    info = json.loads((runs/'E230/summary.json').read_text())
    calib, test = info['calibration'], info['test']
    train = (data/'train.txt').read_text().splitlines()
    assert calib == train[::6] and test == (data/'test.txt').read_text().splitlines()
    assert not set(train).intersection(test)
    scene, degree = load_cloud(root/'FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply')
    _, _, k, views = models(data)
    labels = torch.as_tensor(np.load(runs/'E230/labels.npy'), dtype=torch.long, device='cuda')
    bits = [1 << i for i in range(int(labels.max()))]
    assignment = labels.new_tensor([0, *bits])[labels]
    prior = torch.load(runs/'E237/masks.pt', map_location='cuda', weights_only=True)
    ref, target = prior['adaptive'], prior['anchored']
    assert target[ref].all() and int(ref.sum()) == 46388 and int(target.sum()) == 46670
    energy, known = observed(scene, data, calib, views, k, degree, assignment, protocol)
    assert int(known.sum()) == info['sensor_confirmed']
    prepare = clock()-start
    def samples(n):
        return training_stacks(scene, views, k, degree, calib, assignment, bits, n)

    risk = None
    variants = [('foreground', True, True), ('joint', False, True), ('no_credit', False, False)]
    if interior:
        risk = interior_prior(samples(interior), ref, target, assignment)
        print('interior candidates', [int(((assignment > 0) & ref & (v == 0)).sum()) for v in risk],
              flush=True)
        variants = [('interior', True, True), ('extended', True, True)]
    if adaptive:
        assert interior
        _, sequence = extend(samples(1), known, assignment, ref, int((target & ~ref).sum()), pool=target)
        variants = [('exposure', True, True), ('isolated', True, True)]
    block = gather(samples(phases), ref, target, assignment, known, sum(bits))
    counts = torch.bincount(block[5], minlength=4).tolist()
    gather_s = clock()-start-prepare
    masks = dict(adaptive=ref, anchored=target)
    selection = {}
    for name, fg, credit in variants:
        begin = clock()
        candidate = target
        if name == 'extended':
            del block
            candidate, _ = extend(samples(1), known, assignment, target, int((target & ~ref).sum())//4)
            block = gather(samples(phases), ref, candidate, assignment, known, sum(bits))
        if adaptive:
            keep, stats = adaptive_exchange(block, ref, target, assignment, risk, sequence, name == 'isolated')
        else:
            keep, stats = solve(block, ref, candidate, assignment, energy.double(), fg, credit, risk)
        stats['constraints'] = torch.bincount(block[5], minlength=4).tolist()
        stats['select_s'] = clock()-begin
        stats['unconfirmed_removed'] = int((ref & ~keep & ~known).sum())
        other = next((key for key, mask in masks.items() if torch.equal(keep, mask)), None)
        stats['same_as'] = other
        selection[name] = stats
        if other is None:
            masks[name] = keep
        print(name, stats, flush=True)
    del block
    out.mkdir(parents=True, exist_ok=False)
    torch.save({key: mask.cpu() for key, mask in masks.items()}, out/'masks.pt')
    original = score_original(scene, data, test, views, k, degree, masks, protocol)
    print('original', original, flush=True)
    report = dict(prepare_s=prepare, gather_s=gather_s, phases=phases, interior=interior, constraints=counts,
                  selection=selection, original=original, calibration=calib, test=test,
                  heldout=info['heldout'], edits={})
    for run in ('E232', 'E233'):
        config = json.loads((runs/run/'summary.json').read_text())
        assert all(config[key] == info[key] for key in ('test', 'calibration', 'heldout'))
        offsets = scene['means'].new_zeros((sum(bits)+1, 3))
        offsets[bits] = offsets.new_tensor(config['offsets_m'])
        begin = clock()
        rows = edited_rows(scene, views, k, degree, test, assignment, known, masks,
                           info['heldout'], offsets, bits, baseline='adaptive',
                           translations_only=run == 'E233', audit_depth=True,
                           secondary=target, audit_unknown=True)
        write(out/f'{run}.csv', rows)
        report['edits'][run] = dict(wall_s=clock()-begin, offsets_m=config['offsets_m'])
        print('evaluated', run, report['edits'][run]['wall_s'], flush=True)
    report['wall_s'] = clock()-start
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--phases', type=int, choices=range(1, 17), default=1)
    parser.add_argument('--interior', type=int, choices=range(1, 17), default=0)
    parser.add_argument('--adaptive', action='store_true')
    args = parser.parse_args()
    main(args.root, args.output, args.phases, args.interior, args.adaptive)
