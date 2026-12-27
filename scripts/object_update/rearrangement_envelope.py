"""Optimize a stationary optical-depth bound that survives changes to foreground placement."""
import argparse
import json
import math
from pathlib import Path

import torch
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics

from controlled import write
from edit_budget import constrained
from exposure_test import read, render
from marginal import prefix
from rearrangement_deficit import (
    Coverage, MAX_RAYS, calibration_rows, gather, new_catalog, refine,
)
from rearrangement_witness import (
    CAMERA_STRIDE, RATIOS, clock, describe_plans, evaluate_layouts, from_view,
    replay_plans, score_static, select_instances, summarize, survey,
)


def envelope(scene, calib, views, k, assignment, known, bits, base):
    """A bound from the stationary splats alone needs only the original projection."""
    cleared = sum(bits)
    energy = torch.zeros_like(base)
    groups = {0: [], 1: [], 2: []}
    for i, name in enumerate(calib):
        stack = from_view(scene, views[name], k, i%16, assignment)
        stack.energy(cleared, energy)
        reference, anchor = stack.arrival(cleared)
        original, old_anchor = stack.arrival(0)
        gap = torch.maximum(reference*.05, reference.new_full((), .15))
        valid = (anchor >= 0) & known[anchor] & (original < reference-gap)
        signatures, _, _ = stack.blockers(bits)
        multi = (signatures & (signatures-1)) > 0
        cohort = ((0, 0, original, (old_anchor >= 0) & known[old_anchor], MAX_RAYS),
                  (1, cleared, reference, valid & ~multi, 4*MAX_RAYS),
                  (2, cleared, reference, valid & multi, 4*MAX_RAYS))
        for key, state, ref, use, limit in cohort:
            block = calibration_rows(stack, state, ref, use, limit=limit)
            if block is not None:
                groups[key].append(block)
    return torch.maximum(base, energy), groups


PARTIAL_DEPTHS = (.32, .52)
PROFILE_TARGETS = {3+i: depth+.015 for i, depth in enumerate(PARTIAL_DEPTHS)}
COMPONENT_DEPTHS = (*PARTIAL_DEPTHS, math.log(2.))
COMPONENT_TARGETS = {5+i: depth+.015 for i, depth in enumerate(COMPONENT_DEPTHS)}
COMPONENT_WEIGHTS = {key: .5 for key in COMPONENT_TARGETS}


def component_profiles(stack, known, bits):
    """Collect optical-depth constraints in each movable object's own projections."""
    visible = (stack.bits > 0).nonzero().flatten()
    if not len(visible):
        return {}
    n = 1 << len(bits)
    key = stack.ray[visible]*n+stack.bits[visible]
    order = key.argsort(stable=True)
    pixel, ray = torch.unique_consecutive(key[order], return_inverse=True)
    index = visible[order]
    g, depth, optical = stack.gaussian[index], stack.depth[index], -stack.log_trans[index]
    before = prefix(optical, ray)
    groups = {}
    for key, threshold in enumerate(COMPONENT_DEPTHS, 5):
        hit = (before <= threshold) & (before+optical > threshold) & known[g]
        ids = hit.nonzero().flatten()
        choices = []
        for bit in bits:
            candidates = ids[pixel[ray[ids]] % n == bit]
            if len(candidates) > MAX_RAYS:
                which = torch.arange(MAX_RAYS, device=g.device)
                candidates = candidates[(which*len(candidates)+len(candidates)//2)//MAX_RAYS]
            choices.append(candidates)
        chosen = torch.cat(choices).sort().values
        if len(chosen):
            limit = depth.new_full((len(pixel),), -torch.inf)
            limit[ray[chosen]] = 1.025*depth[chosen]
            use = depth <= limit[ray]
            groups[key] = g[use], torch.searchsorted(ray[chosen], ray[use]), optical[use], len(chosen)
    return groups


def partial_profiles(scene, calib, views, k, assignment, known, bits, components=False):
    """Protect earlier stationary evidence when foreground supplies part of the ray opacity."""
    cleared = sum(bits)
    groups = {key: [] for key in (PROFILE_TARGETS | (COMPONENT_TARGETS if components else {}))}
    for i, name in enumerate(calib):
        stack = from_view(scene, views[name], k, i%16, assignment)
        original, _ = stack.arrival(0)
        before, step = stack.blend(cleared)
        for key, threshold in enumerate(PARTIAL_DEPTHS, 3):
            ref, anchor = stack.crossing(before, step, -threshold)
            gap = torch.maximum(ref*.05, ref.new_full((), .15))
            protected = (anchor >= 0) & known[anchor] & (original < ref-gap)
            block = calibration_rows(stack, cleared, ref, protected, limit=4*MAX_RAYS)
            if block is not None:
                groups[key].append(block)
        if components:
            for key, block in component_profiles(stack, known, bits).items():
                groups[key].append(block)
    return groups


@torch.no_grad()
def main(root, old_paths, out, seed=21500, profile=False, arm=None, ratios=RATIOS, rgb_only=False, components=False):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    begin = clock()
    scene, ids, views, k, train, test, data = read(root)
    labels, bits, assignment = select_instances(ids, scene['means'])
    calib = train[::CAMERA_STRIDE]
    prior = [json.loads((p/'summary.json').read_text()) for p in old_paths]
    assert all(p['labels'] == labels and p['test_names'] == test for p in prior)
    available, heldout = new_catalog(bits, {s for p in prior for s in p['heldout']}, seed=seed)
    base, known, counts = survey(scene, calib, views, k, bits, assignment)
    plan = replay_plans(available, bits, counts)
    plans = {key: states for key, states in plan.items() if key not in ('witness', 'static')}
    checked = describe_plans(plans, counts, heldout)
    print('plans', checked, 'heldout', heldout, flush=True)
    masks, timing = {}, {}
    common_s = clock()-begin
    plans_for_fit = dict(plans, envelope=[])
    if profile:
        plans_for_fit['profile'] = []
    if components:
        plans_for_fit['components'] = []
    if arm:
        plans_for_fit = {arm: plans_for_fit[arm]}
    saved = None
    for mode, states in plans_for_fit.items():
        start = clock()
        reused_s = 0.
        targets = None
        weights = None
        if mode in ('envelope', 'profile', 'components'):
            if saved is None:
                rank, groups = envelope(scene, calib, views, k, assignment, known, bits, base)
            else:
                rank, groups, reused_s = saved
            if mode in ('profile', 'components'):
                groups = groups | partial_profiles(scene, calib, views, k, assignment, known, bits,
                                                    components=mode == 'components')
                targets = PROFILE_TARGETS
                if mode == 'components':
                    targets = targets | COMPONENT_TARGETS
                    weights = COMPONENT_WEIGHTS
            elif 'profile' in plans_for_fit or 'components' in plans_for_fit:
                saved = rank, groups, clock()-start
        else:
            rank, groups = gather(scene, calib, views, k, assignment, known, [0, *states], base)
        coverage = Coverage(groups, len(ids), targets, weights)
        prepare_s = clock()-start+reused_s
        for ratio in ratios:
            start = clock()
            seed, cert = constrained(base, rank, int(ratio*len(ids)))
            select_s = clock()-start
            if mode == 'envelope' and not arm:
                masks[ratio, 'cleared_energy'] = seed
                timing[f'{ratio}_cleared_energy'] = dict(count=int(seed.sum()), build_s=prepare_s+select_s, cert=cert)
            start = clock()
            result, trace, cost = refine(coverage, base, seed)
            runtime = clock()-start+prepare_s+select_s
            name = mode+'_cover'
            masks[ratio, name] = result
            timing[f'{ratio}_{name}'] = dict(build_s=runtime, trace=trace, cost=cost,
                                            count=int(result.sum()), rays=len(coverage.weights), entries=len(coverage.row))
            print(ratio, name, runtime, trace, flush=True)
        del coverage, groups, rank
    train_states = {mode: [sum(bits)] if mode in ('envelope', 'profile', 'components') else states
                    for mode, states in plans_for_fit.items()}
    torch.save(dict(masks=masks, instances=labels, calibration=calib, test=test,
                    training_states=train_states, heldout_states=heldout), out/'plans.pt')
    after_fit = clock()
    lp = LPIPS().cuda().eval()
    warm = render(scene, views[calib[0]], k)[0].permute(2, 0, 1)
    ImageMetrics(lp).add([(warm, warm)])
    for (ratio, name), mask in masks.items():
        start = clock()
        metrics = score_static(scene, views, k, test, data, lp, mask)
        timing[f'{ratio}_{name}'].update(metrics, test_s=clock()-start)
    info = dict(timing=timing, plans=checked, heldout=heldout, test_names=test, calibration=calib, labels=labels,
                common_s=common_s, fit_s=after_fit-begin)
    if not rgb_only:
        start = clock()
        rows = evaluate_layouts(scene, views, k, test, assignment, bits, heldout, known, masks, certify=profile)
        write(out/'geometry.csv', rows)
        info.update(geometry=summarize(rows, masks), geometry_s=clock()-start)
    info['wall_s'] = clock()-begin
    (out/'summary.json').write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('prior', type=Path, nargs='+')
    parser.add_argument('--seed', type=int, default=21500)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--arm', choices=['single', 'random_1', 'random_2', 'random_3', 'envelope', 'profile', 'components'])
    parser.add_argument('--components', action='store_true')
    parser.add_argument('--ratio', type=float, choices=RATIOS, action='append')
    parser.add_argument('--rgb-only', action='store_true')
    cfg = parser.parse_args()
    main(cfg.root, cfg.prior, cfg.out, cfg.seed, cfg.profile or cfg.components or cfg.arm in ('profile', 'components'),
         cfg.arm, cfg.ratio or RATIOS, cfg.rgb_only, cfg.components or cfg.arm == 'components')
