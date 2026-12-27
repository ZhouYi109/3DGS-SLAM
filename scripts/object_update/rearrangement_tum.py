"""Test semantic-component optical depth on the fixed TUM desk split."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics

from controlled import write
from edit_budget import constrained
from exposure_test import rays
from rearrangement_deficit import Coverage, MAX_RAYS, calibration_rows, refine
from rearrangement_envelope import (
    COMPONENT_TARGETS, COMPONENT_WEIGHTS, PARTIAL_DEPTHS, PROFILE_TARGETS, component_profiles,
)
from rearrangement_shift import pose
from rearrangement_witness import MIN_VIEWS, VISIBLE_WEIGHT, RayStack, clock
from score_tum_rgbd import load_cloud
from tum_semantic_demo import models, raster


STRIDE = 6
BITS = [1, 2, 4, 8]
ALL = sum(BITS)
RATIO = .5


def gap(depth):
    return (depth*.02).clamp_min(.025)


def depth_png(path, scale, device):
    with Image.open(path) as image:
        return torch.as_tensor(np.array(image, dtype='f4'), device=device).flatten()/scale


def stack_for(scene, view, k, degree, phase, assignment):
    _, _, meta = raster(scene, view, k, 640, 480, degree)
    pixel, rows, alpha = rays(meta, phase)
    return RayStack(pixel, rows, alpha, meta['depths'][0], assignment)


def layouts():
    generator = np.random.default_rng(22800)
    pool = []
    test = []
    for count, n_test in ((2, 3), (3, 2)):
        options = generator.permutation([sum(group) for group in itertools.combinations(BITS, count)])
        test.extend(map(int, options[:n_test]))
        pool.extend(map(int, options[n_test:]))
    return pool, test


def observed(scene, data, names, views, k, degree, assignment, protocol):
    base = torch.zeros_like(scene['opacities'])
    seen = torch.zeros_like(assignment)
    near, far = protocol['depth_range']
    for index, name in enumerate(names):
        stack = stack_for(scene, views[name], k, degree, index%16, assignment)
        before, step = stack.blend(0)
        weight = -step.expm1()*before.exp()
        base.index_add_(0, stack.gaussian, weight.square())
        depth = depth_png(data/'replay_train_depth'/name, protocol['depth_scale'], base.device)
        measured = depth[stack.pixel][stack.ray]
        agrees = (measured >= near) & (measured <= far) & (
            (stack.depth-measured).abs() <= 2*gap(measured))
        seen[stack.gaussian[agrees & (weight >= VISIBLE_WEIGHT)].unique()] += 1
    return base, seen >= MIN_VIEWS


def expanded_layouts(scene, names, views, k, degree, assignment, known, bits):
    """Rank occluder pairs on training rays, reserving separate random layouts."""
    pairs = list(itertools.combinations(bits, 2))
    counts = torch.zeros((len(bits), len(bits)), device=assignment.device)
    for index, name in enumerate(names):
        stack = stack_for(scene, views[name], k, degree, index%16, assignment)
        ref, anchor = stack.arrival(sum(bits))
        valid = (anchor >= 0) & known[anchor]
        front = (stack.bits > 0) & (stack.depth < (ref-gap(ref))[stack.ray])
        layers = ref.new_zeros((len(bits), len(ref)))
        slot = stack.bits[front].float().log2().long()
        layers.index_put_((slot, stack.ray[front]), -stack.log_trans[front], accumulate=True)
        opaque = ((layers >= .35) & valid).float()
        counts += opaque @ opaque.T
    matrix = counts.cpu().numpy()
    support = {a+b: int(matrix[bits.index(a), bits.index(b)]) for a, b in pairs}
    rng = np.random.default_rng(22900)
    random_test, replay = [], []
    for size, count in ((2, 3), (3, 2)):
        options = rng.permutation([sum(item) for item in itertools.combinations(bits, size)])
        random_test.extend(map(int, options[:count]))
        replay.extend(map(int, options[count:2*count]))
    focused = []
    for pair in sorted(support, key=support.get, reverse=True):
        if not support[pair]:
            break
        if len(focused) < 3:
            if pair not in random_test + replay:
                focused.append(pair)
        else:
            choices = [pair+bit for bit in bits if not pair & bit and
                       pair+bit not in focused+random_test+replay]
            focused.append(int(rng.choice(choices)))
        if len(focused) == 5:
            break
    return replay, random_test, focused, support


def collect(scene, names, views, k, degree, assignment, known, base, replay, bits=BITS):
    cleared = sum(bits)
    groups = defaultdict(list)
    energy = {state: torch.zeros_like(base) for state in (cleared, *replay)}
    for index, name in enumerate(names):
        stack = stack_for(scene, views[name], k, degree, index%16, assignment)
        original, _ = stack.arrival(0)
        for state in (0, cleared, *replay):
            ref, anchor = stack.arrival(state)
            valid = (anchor >= 0) & known[anchor]
            if state:
                stack.energy(state, energy[state])
                valid &= (original < ref-gap(ref)) & (assignment[anchor] == 0)
            block = calibration_rows(stack, state, ref, valid, limit=MAX_RAYS if state != cleared else 4*MAX_RAYS)
            if block is not None:
                groups[state].append(block)
        before, step = stack.blend(cleared)
        for key, threshold in enumerate(PARTIAL_DEPTHS, 3):
            ref, anchor = stack.crossing(before, step, -threshold)
            valid = (anchor >= 0) & known[anchor] & (original < ref-gap(ref))
            block = calibration_rows(stack, cleared, ref, valid, limit=4*MAX_RAYS)
            if block is not None:
                groups[-key].append(block)
        for key, block in component_profiles(stack, known, bits).items():
            groups[-key].append(block)
    stationary_rank = torch.maximum(base, energy[cleared])
    replay_rank = torch.stack([base, *(energy[state] for state in replay)]).amax(0)
    return stationary_rank, replay_rank, groups


def select(base, stationary_rank, replay_rank, groups, replay, cleared=ALL):
    count = int(len(base)*RATIO)
    masks = {'static': torch.zeros_like(base, dtype=torch.bool)}
    masks['static'][base.topk(count).indices] = True
    stats = {}
    plan = {
        'replay': [0, *replay],
        'stationary': [0, cleared, *(-key for key in PROFILE_TARGETS)],
        'components': [0, cleared, *(-key for key in PROFILE_TARGETS | COMPONENT_TARGETS)],
    }
    targets = {-key: value for key, value in (PROFILE_TARGETS | COMPONENT_TARGETS).items()}
    weights = {-key: value for key, value in COMPONENT_WEIGHTS.items()}
    for method, keys in plan.items():
        start = clock()
        coverage = Coverage({key: groups[key] for key in keys}, len(base), targets, weights)
        rank = replay_rank if method == 'replay' else stationary_rank
        seed, _ = constrained(base, rank, count)
        mask, losses, ratio = refine(coverage, base, seed)
        masks[method] = mask
        stats[method] = dict(select_s=clock()-start, constraints=len(coverage.weights),
                             loss_trace=losses, static_energy_ratio=ratio)
    masks['full'] = torch.ones_like(masks['static'])
    return masks, stats


def score_original(scene, data, names, views, k, degree, masks, protocol):
    from gsplat import rasterization

    near, far = protocol['depth_range']
    lpips = LPIPS().cuda().eval()
    results = {}
    for method, keep in masks.items():
        start = clock()
        cloud = {key: values[keep] for key, values in scene.items()}
        metric = ImageMetrics(lpips)
        pixels = 0
        absolute = 0.
        for name in names:
            rgbd, alpha, _ = rasterization(
                **cloud, viewmats=views[name], Ks=k, width=640, height=480, sh_degree=degree,
                packed=True, render_mode='RGB+ED', eps2d=.3,
            )
            rgb = (rgbd[0, ..., :3].clamp(0, 1)*255).round().byte().permute(2, 0, 1)
            with Image.open(data/'images'/name) as image:
                capture = torch.as_tensor(np.array(image.convert('RGB')), device=rgb.device).permute(2, 0, 1)
            metric.add([(rgb, capture)])
            gt = depth_png(data/'test_depth'/name, protocol['depth_scale'], rgb.device)
            valid = (gt >= near) & (gt <= far)
            pred = rgbd[0, ..., 3].flatten()
            covered = (alpha.flatten() >= .5) & torch.isfinite(pred) & (pred > 0)
            pixels += int(valid.sum())
            absolute += float((torch.where(covered, pred, far)-gt).abs()[valid].sum())
        scores = {key: float(values.mean()) for key, values in metric.per_view_scores().items()}
        results[method] = dict(**scores, depth_mae_m=absolute/pixels, valid_depth_pixels=pixels,
                               gaussians=int(keep.sum()), test_s=clock()-start)
    return results


def edited_rows(scene, views, k, degree, names, assignment, known, masks, states, offsets, bits=BITS,
                baseline=None, translations_only=False, audit_depth=False, secondary=None,
                audit_unknown=False):
    shifted = {state: pose(scene, assignment, state, offsets) for state in states}
    rows = []
    for index, name in enumerate(names):
        phase = index%16
        original = stack_for(scene, views[name], k, degree, phase, assignment)
        start_depth, _ = original.arrival(0)
        initial = start_depth.new_full((640*480,), torch.inf)
        initial[original.pixel] = start_depth
        if not translations_only:
            singles = torch.stack([original.arrival(state)[0] for state in bits])
        counted = torch.zeros_like(start_depth, dtype=torch.bool)
        for state in states:
            moved = stack_for(shifted[state], views[name], k, degree, phase, assignment)
            for stack, removed, edit in ((original, state, 'removed'), (moved, 0, 'translated')):
                if translations_only and edit == 'removed':
                    continue
                ref, anchor = stack.arrival(removed)
                valid = (anchor >= 0) & known[anchor]
                component = assignment[anchor]
                reveal = valid & (component == 0) & (initial[stack.pixel] < ref-gap(ref))
                regions = {'revealed_static': reveal}
                if edit == 'removed':
                    joint = reveal & ~((singles-ref).abs() <= gap(ref)).any(0)
                    regions['joint_reveal'] = joint
                    regions['unique_joint'] = joint & ~counted
                    counted |= joint
                else:
                    regions['moved_object'] = valid & ((component & state) != 0)
                if baseline is not None:
                    baseline_depth, _ = stack.arrival(removed, masks[baseline])
                    baseline_hits = (baseline_depth-ref).abs()/ref <= .05
                    if audit_depth:
                        regions['all_known_static'] = valid & (component == 0)
                        if audit_unknown:
                            regions['unconfirmed_static'] = (anchor >= 0) & ~known[anchor] & (component == 0)
                    if secondary is not None:
                        second_depth, _ = stack.arrival(removed, secondary)
                        second_hits = (second_depth-ref).abs()/ref <= .05
                for method, keep in masks.items():
                    pred, _ = stack.arrival(removed, keep)
                    for region, select in regions.items():
                        if not select.any():
                            continue
                        error = (pred[select]-ref[select]).abs()/ref[select]
                        hit = error <= .05
                        row = dict(frame=name, edit=edit, layout=state, region=region,
                                   method=method, rays=len(error), hits=int(hit.sum()),
                                   finite=int(torch.isfinite(error).sum()))
                        if baseline is not None:
                            prior = baseline_hits[select]
                            row.update(gained=int((hit & ~prior).sum()), lost=int((~hit & prior).sum()))
                            if audit_depth:
                                previous = baseline_depth[select]
                                row.update(later=int((pred[select] > previous).sum()),
                                           earlier=int((pred[select] < previous).sum()))
                            if secondary is not None:
                                prior = second_hits[select]
                                row.update(second_gained=int((hit & ~prior).sum()),
                                           second_lost=int((~hit & prior).sum()),
                                           second_later=int((pred[select] > second_depth[select]).sum()))
                        rows.append(row)
    return rows


@torch.no_grad()
def main(root, out, expanded=False):
    start = clock()
    torch.set_num_threads(2)
    data = root/'datasets/tum/E226'
    model = root/'FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply'
    protocol = json.loads((data/'protocol.json').read_text())
    train, test = [(data/f'{part}.txt').read_text().splitlines() for part in ('train', 'test')]
    assert len(train) == 499 and len(test) == 72 and not set(train) & set(test)
    calib = train[::STRIDE]
    width, height, k, views = models(data)
    assert (width, height) == (640, 480)
    scene, degree = load_cloud(model)
    labels = np.load(root/'FlashSplat/runs/E227/labels.npy')
    assert len(labels) == len(scene['means']) and set(labels) == set(range(5))
    if expanded:
        extra = np.load(root/'FlashSplat/runs/E229/labels.npy')
        assert labels.shape == extra.shape and set(extra) == set(range(10))
        labels = np.where(labels > 0, labels, np.where(extra > 0, extra+4, 0))
    bits = [1 << i for i in range(int(labels.max()))]
    table = scene['means'].new_tensor([0, *bits], dtype=torch.long)
    assignment = table[torch.as_tensor(labels, device=table.device, dtype=torch.long)]
    base, known = observed(scene, data, calib, views, k, degree, assignment, protocol)
    replay, random_test = layouts()
    focused, support = [], {}
    if expanded:
        replay, random_test, focused, support = expanded_layouts(
            scene, calib, views, k, degree, assignment, known, bits)
    heldout = random_test+focused
    assert not set(replay) & set(heldout) and len(heldout) == len(set(heldout))
    print('Calibration', len(calib), 'sensor-confirmed', int(known.sum()), 'replay', replay, 'holdout', heldout, flush=True)
    stationary_rank, replay_rank, groups = collect(scene, calib, views, k, degree, assignment, known, base, replay, bits)
    fit_data_s = clock()-start
    masks, stats = select(base, stationary_rank, replay_rank, groups, replay, sum(bits))
    out.mkdir(parents=True, exist_ok=False)
    torch.save({method: keep.cpu() for method, keep in masks.items()}, out/'masks.pt')
    np.save(out/'labels.npy', labels)
    offsets = scene['means'].new_zeros((sum(bits)+1, 3))
    rng = np.random.default_rng(22801)
    angles = rng.uniform(-np.pi, np.pi, len(bits))
    lengths = rng.uniform(.2, .45, len(bits))
    offsets[bits, :2] = offsets.new_tensor(lengths[:, None]*np.column_stack((np.cos(angles), np.sin(angles))))
    original = score_original(scene, data, test, views, k, degree, masks, protocol)
    print('Original', original, flush=True)
    edit_start = clock()
    rows = edited_rows(scene, views, k, degree, test, assignment, known, masks, heldout, offsets, bits)
    write(out/'edits.csv', rows)
    by_region = defaultdict(lambda: dict(hits=0, rays=0, finite=0))
    for row in rows:
        total = by_region[f"{row['method']}/{row['edit']}/{row['region']}"]
        for field in total:
            total[field] += row[field]
    info = dict(calibration=calib, test=test, replay=replay, heldout=heldout, offsets_m=offsets[bits].tolist(),
                random_test=random_test, focused=focused, training_pair_support=support,
                label_counts=np.bincount(labels).tolist(),
                sensor_confirmed=int(known.sum()), fit_data_s=fit_data_s, selection=stats, original=original,
                edits=dict(by_region), edit_s=clock()-edit_start, wall_s=clock()-start)
    (out/'summary.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--expanded', action='store_true')
    args = parser.parse_args()
    main(args.root, args.output, args.expanded)
