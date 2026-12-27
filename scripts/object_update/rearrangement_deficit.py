"""Preserve first arrivals across edits by optimizing their retained optical depth."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics

from controlled import write
from edit_budget import constrained
from exposure_test import read, render
from rearrangement_witness import (
    CAMERA_STRIDE, RATIOS, clock, describe_plans, evaluate_layouts, from_view,
    replay_plans, score_static, select_instances, summarize, survey,
)


HALF_ALPHA = math.log(2.)
TARGET = HALF_ALPHA+.03
MAX_RAYS = 160
ITERATIONS = 8


def new_catalog(bits, previous, seed=21200):
    groups = {n: [sum(x) for x in itertools.combinations(bits, n)] for n in (2, 3, 4)}
    rng = np.random.default_rng(seed)
    heldout = [int(v) for n, values in groups.items()
               for v in rng.choice([v for v in values if v not in previous], 4, replace=False)]
    return {n: [v for v in group if v not in heldout] for n, group in groups.items()}, heldout


def ray_window(stack, state, reference, ray_mask, front_factor=1.025):
    active = ((stack.bits & state) == 0) & (stack.depth <= (reference*front_factor)[stack.ray])
    return active & ray_mask[stack.ray]


def deficit_signatures(scene, calib, views, k, bits, assignment, known, seed):
    """Find foreground groups hiding surface rays lost in one prospective compressed map."""
    count = np.zeros(1 << len(bits), dtype=np.float64)
    all_removed = sum(bits)
    for i, name in enumerate(calib):
        stack = from_view(scene, views[name], k, i%16, assignment)
        signatures, anchor, valid = stack.blockers(bits)
        reference, _ = stack.arrival(all_removed)
        valid &= known[anchor]
        hits = ray_window(stack, all_removed, reference, valid) & seed[stack.gaussian]
        total = stack.depth.new_zeros(len(reference))
        total.index_add_(0, stack.ray[hits], -stack.log_trans[hits])
        deficit = (TARGET-total[valid]).clamp_min(0.)
        weighted = torch.bincount(signatures[valid], weights=deficit, minlength=len(count))
        count += weighted.cpu().numpy()
    joint = np.array([int(i).bit_count() in (2, 3) for i in range(len(count))])
    return np.where(joint, count, 0.)


class Coverage:
    """Optical depth through the tolerance band is additive for fixed-pose subset pruning."""

    def __init__(self, groups, n_gaussians, targets=None, group_weights=None):
        col, row, tau, weights, thresholds = [], [], [], [], []
        offset = 0
        for state, blocks in groups.items():
            if not blocks:
                continue
            n = sum(block[3] for block in blocks)
            group_weight = group_weights.get(state, 1.) if group_weights is not None else 1.
            for g, r, opacity, size in blocks:
                row.append(r+offset)
                col.append(g)
                tau.append(opacity)
                weights.append(opacity.new_full((size,), group_weight*(1. if state else .5)/n))
                thresholds.append(opacity.new_full((size,), TARGET if targets is None else targets.get(state, TARGET)))
                offset += size
        self.row, self.col = torch.cat(row), torch.cat(col)
        self.tau, self.weights = torch.cat(tau), torch.cat(weights)
        self.thresholds = torch.cat(thresholds)
        self.n_gaussians = n_gaussians

    def total(self, keep):
        return torch.zeros_like(self.weights).index_add_(0, self.row, self.tau*keep[self.col])

    def loss(self, keep):
        return (self.weights*(self.thresholds-self.total(keep)).clamp_min(0.)).sum()

    def marginal(self, keep):
        current = self.total(keep)
        slack = (self.thresholds-current)[self.row]
        present = keep[self.col]
        change = torch.where(present, ((slack+self.tau).clamp_min(0.)-slack.clamp_min(0.)),
                             torch.minimum(slack.clamp_min(0.), self.tau))
        return change.new_zeros(self.n_gaussians).index_add_(0, self.col, change*self.weights[self.row])


def calibration_rows(stack, state, reference, valid, limit=MAX_RAYS):
    chosen = valid.nonzero().flatten()
    if not len(chosen):
        return None
    if len(chosen) > limit:
        which = torch.arange(limit, device=chosen.device)
        chosen = chosen[(which*len(chosen)+len(chosen)//2)//limit]
    subset = torch.zeros_like(valid)
    subset[chosen] = True
    hits = ray_window(stack, state, reference, subset)
    return stack.gaussian[hits], torch.searchsorted(chosen, stack.ray[hits]), -stack.log_trans[hits], len(chosen)


def gather(scene, calib, views, k, assignment, known, states, base):
    energy = {s: torch.zeros_like(base) for s in states if s}
    groups = {state: [] for state in states}
    for i, name in enumerate(calib):
        stack = from_view(scene, views[name], k, i%16, assignment)
        before, _ = stack.arrival(0)
        for state in states:
            if state:
                stack.energy(state, energy[state])
            ref, anchor = stack.arrival(state)
            valid = (anchor >= 0) & known[anchor]
            if state:
                valid &= (assignment[anchor] == 0) & (before < ref-torch.maximum(ref*.05, ref.new_full((), .15)))
            result = calibration_rows(stack, state, ref, valid)
            if result is not None:
                groups[state].append(result)
    rank = torch.stack([base, *energy.values()]).amax(0)
    return rank, groups


def refine(coverage, base, initial):
    """Accept an exchange only when the exact joint coverage deficit decreases."""
    keep = initial
    count = int(keep.sum())
    current = float(coverage.loss(keep))
    trace = [current]
    for _ in range(ITERATIONS):
        importance = coverage.marginal(keep)
        positive = importance[importance > 0]
        if not len(positive):
            break
        pivot = positive.quantile(.75)
        best, loss = keep, current
        for trust in (.25, .8, 2.5):
            proposal, _ = constrained(base, importance+keep*(trust*pivot), count)
            candidate_loss = float(coverage.loss(proposal))
            if candidate_loss < loss-1e-7:
                best, loss = proposal, candidate_loss
        if loss == current:
            break
        keep, current = best, loss
        trace.append(current)
    reference = float(base[~torch.zeros_like(initial).scatter_(0, base.topk(count).indices, True)].sum())
    cost = float(base[~keep].sum())
    assert int(keep.sum()) == count and cost <= 1.10001*reference
    return keep, trace, cost/reference


def coverage_oracle():
    """Two same-surface contributors can replace a much more visible irrelevant splat."""
    idx = torch.tensor([0, 1, 2], device='cuda')
    tau = torch.tensor([.4, .38, .6], device='cuda')
    budget = Coverage({1: [(idx, idx.new_tensor([0, 0, 1]), tau, 2)]}, 4)
    initial = idx.new_tensor([1, 0, 1, 1]).bool()
    assert abs(float(budget.total(initial)[0])-.4) < 1e-6
    assert abs(float(budget.marginal(initial)[1]) - (TARGET-.4)/2) < 1e-6
    base = torch.tensor([1., .99, 1., 1.], device='cuda')
    result, trace, _ = refine(budget, base, initial)
    assert bool(result[1]) and len(trace) > 1 and trace[-1] < trace[0]
    return trace


@torch.no_grad()
def main(root, previous, out, fit_only):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    begin = clock()
    oracle = coverage_oracle()
    scene, ids, views, k, train, test, data = read(root)
    labels, bits, assignment = select_instances(ids, scene['means'])
    calib = train[::CAMERA_STRIDE]
    old = json.loads((previous/'summary.json').read_text())
    assert test == old['test_names'] and labels == old['labels']
    available, heldout = new_catalog(bits, old['heldout'])
    base, known, raw_counts = survey(scene, calib, views, k, bits, assignment)
    seed, _ = constrained(base, base, int(.5*len(ids)))
    raw_plans = replay_plans(available, bits, raw_counts)
    before_deficit = clock()
    deficits = deficit_signatures(scene, calib, views, k, bits, assignment, known, seed)
    deficit_s = clock()-before_deficit
    plans = dict(static=[], single=bits, **{f'random_{i}': raw_plans[f'random_{i}'] for i in range(1, 4)},
                 visible=raw_plans['witness'], residual=replay_plans(available, bits, deficits)['witness'])
    checked = describe_plans(plans, raw_counts, heldout)
    print('planned', checked, 'residual survey seconds', deficit_s, flush=True)
    common_s = before_deficit-begin
    masks, timing = {}, {}
    for name, states in plans.items():
        start = clock()
        rank, groups = gather(scene, calib, views, k, assignment, known, [0, *states], base)
        coverage = Coverage(groups, len(ids))
        replay_s = clock()-start+(deficit_s if name == 'residual' else 0.)
        for ratio in RATIOS:
            start = clock()
            initial, cert = constrained(base, rank, int(ratio*len(ids)))
            select_s = clock()-start
            timing[f'{ratio}_{name}'] = dict(build_s=replay_s+select_s, count=int(initial.sum()), cert=cert)
            if name in ('static', 'single', 'random_1', 'random_2', 'random_3', 'residual'):
                masks[ratio, name] = initial
            start = clock()
            better, trace, cost = refine(coverage, base, initial)
            mode = name+'_cover'
            masks[ratio, mode] = better
            runtime = replay_s+select_s+clock()-start
            timing[f'{ratio}_{mode}'] = dict(build_s=runtime, count=int(better.sum()), trace=trace, cost=cost,
                                            rays=len(coverage.weights), entries=len(coverage.row))
            print(ratio, mode, trace, cost, runtime, flush=True)
        del coverage, groups, rank
    torch.save(dict(masks=masks, instances=labels, calibration=calib, test=test, training_states=plans,
                    heldout_states=heldout), out/'plans.pt')
    summary = dict(timing=timing, common_s=common_s, deficit_s=deficit_s, oracle=oracle, plans=checked,
                   heldout=heldout, calibration=calib, labels=labels, test_names=test, fit_s=clock()-begin)
    if not fit_only:
        scoring = clock()
        lp = LPIPS().cuda().eval()
        warm = render(scene, views[calib[0]], k)[0].permute(2, 0, 1)
        ImageMetrics(lp).add([(warm, warm)])
        for (ratio, name), mask in masks.items():
            start = clock()
            values = score_static(scene, views, k, test, data, lp, mask)
            timing[f'{ratio}_{name}'].update(values, test_s=clock()-start)
        geometry_start = clock()
        rows = evaluate_layouts(scene, views, k, test, assignment, bits, heldout, known, masks)
        write(out/'geometry.csv', rows)
        summary.update(geometry=summarize(rows, masks), rgb_s=geometry_start-scoring, geometry_s=clock()-geometry_start)
    summary['wall_s'] = clock()-begin
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fit-only', action='store_true')
    cfg = parser.parse_args()
    main(cfg.root, cfg.previous, cfg.output, cfg.fit_only)
