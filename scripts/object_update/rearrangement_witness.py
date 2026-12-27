"""Matched replay budgets for preserving measured surface support under object removal."""
import argparse
import itertools
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lpipsPyTorch import LPIPS
from PIL import Image
from utils.image_utils import ImageMetrics

from controlled import write
from edit_budget import constrained
from exposure_test import rays, read, render
from marginal import prefix


CAMERA_STRIDE = 12
VISIBLE_WEIGHT = .015
MIN_VIEWS = 2
HIT = math.log(.5)
RATIOS = (.5, .75)
RANDOM_SEEDS = (20901, 20902, 20903)
SCHEDULE = (2, 2, 2, 2, 3, 3, 3, 3)


def clock():
    torch.cuda.synchronize()
    return perf_counter()


class RayStack:
    def __init__(self, pixel, gaussian, alpha, depths, bits):
        self.gaussian = gaussian
        self.alpha = alpha
        self.depth = depths[gaussian]
        self.bits = bits[gaussian]
        self.pixel, self.ray = torch.unique_consecutive(pixel, return_inverse=True)
        self.log_trans = torch.log1p(-alpha)

    def blend(self, removed, keep=None):
        on = (self.bits & removed) == 0
        if keep is not None:
            on &= keep[self.gaussian]
        log_step = self.log_trans * on
        return prefix(log_step, self.ray), log_step

    def arrival(self, removed, keep=None, threshold=HIT):
        before, step = self.blend(removed, keep)
        return self.crossing(before, step, threshold)

    def crossing(self, before, step, threshold):
        hit = (before >= threshold) & (before + step < threshold)
        depth = self.depth.new_full((len(self.pixel),), float('inf'))
        gaussian = self.gaussian.new_full(depth.shape, -1)
        depth[self.ray[hit]] = self.depth[hit]
        gaussian[self.ray[hit]] = self.gaussian[hit]
        return depth, gaussian

    def energy(self, state, out):
        before, step = self.blend(state)
        weights = -step.expm1() * before.exp()
        return out.index_add_(0, self.gaussian, weights.square())

    def blockers(self, bits):
        """Return the distinct thick movable layers before the stationary half-alpha hit."""
        background, anchor = self.arrival(sum(bits))
        original, _ = self.arrival(0)
        gap = torch.maximum(background * .05, background.new_full((), .15))
        front = (self.depth < (background-gap)[self.ray]) & (self.bits > 0)
        layers = self.depth.new_zeros((len(bits), len(self.pixel)))
        active = self.bits[front]
        slot = active.float().log2().long()
        layers.flatten().index_add_(0, slot*len(self.pixel)+self.ray[front], -self.log_trans[front])
        bit_values = torch.as_tensor(bits, dtype=torch.long, device=self.depth.device)
        signature = ((layers >= .35) * bit_values[:, None]).sum(0)
        valid = (anchor >= 0) & (original < background-gap)
        return signature, anchor, valid


def from_view(scene, view, k, phase, assignments):
    _, meta = render(scene, view, k)
    pixel, rows, alpha = rays(meta, phase)
    return RayStack(pixel, rows, alpha, meta['depths'][0], assignments)


def visibility_oracle():
    """Controlled case: two individually opaque movers cover a known third surface."""
    i = torch.arange(3, device='cuda')
    stack = RayStack(i*0, i, torch.tensor([.82, .78, .87], device='cuda'),
                     torch.tensor([2., 3., 4.], device='cuda'), i.new_tensor([1, 2, 0]))
    expected = [2., 3., 2., 4.]
    observed = [float(stack.arrival(x)[0][0]) for x in range(4)]
    assert expected == observed
    result, source, valid = stack.blockers([1, 2])
    assert int(result[0]) == 3 and int(source[0]) == 2 and bool(valid[0])
    missing_depth, _ = stack.arrival(3, i < 2)
    assert torch.isinf(missing_depth).all()
    return dict(removed_masks=list(range(4)), exact_depth_m=observed, joint_witness_mask=int(result[0]))


def select_instances(ids, means):
    """Fixed two archived vehicles, then the largest compact pseudo-instances."""
    rows = ids.cpu().numpy()
    xyz = means.cpu().numpy()
    labels = [257, 258]
    for gid in np.argsort(-np.bincount(rows), kind='stable'):
        if gid in (0, 1, *labels):
            continue
        subset = xyz[rows == gid]
        if len(subset) < 64:
            continue
        box = np.quantile(subset, .95, axis=0)-np.quantile(subset, .05, axis=0)
        if np.linalg.norm(box) <= 8.:
            labels.append(int(gid))
        if len(labels) == len(SCHEDULE):
            break
    assert len(labels) == len(SCHEDULE) and all(np.any(rows == gid) for gid in labels)
    lookup = torch.zeros(int(ids.max())+1, dtype=torch.long, device=ids.device)
    bits = [1 << i for i in range(len(labels))]
    lookup[labels] = lookup.new_tensor(bits)
    return labels, bits, lookup[ids]


def catalog(bits):
    groups = {n: np.array([sum(x) for x in itertools.combinations(bits, n)]) for n in (2, 3, 4)}
    reserve = np.random.default_rng(20900)
    heldout = [int(m) for n in (2, 3, 4) for m in reserve.choice(groups[n], 4, replace=False)]
    train = {n: [int(m) for m in group if m not in heldout] for n, group in groups.items()}
    return train, heldout


def replay_plans(available, bits, counts):
    def sample(rng, weighted):
        pool = {n: rng.permutation(c).tolist() for n, c in available.items()}
        choice = []
        residual = counts.copy()
        for n in SCHEDULE:
            candidates = pool[n]
            new_cover = [(signatures & option) == signatures for option in candidates]
            pick = int(np.argmax([residual[mask].sum() for mask in new_cover])) if weighted else 0
            choice.append(candidates.pop(pick))
            residual[new_cover[pick]] = 0
        return choice

    signatures = np.arange(len(counts))
    plans = {'static': [], 'single': bits}
    plans.update({f'random_{i}': sample(np.random.default_rng(seed), False)
                  for i, seed in enumerate(RANDOM_SEEDS, 1)})
    plans['witness'] = sample(np.random.default_rng(RANDOM_SEEDS[0]), True)
    return plans


def describe_plans(plans, counts, heldout):
    signatures = np.arange(len(counts))
    checked = {}
    for mode, states in plans.items():
        assert len(set(states)) == len(states) and not set(states).intersection(heldout)
        covered = np.zeros(len(signatures), dtype=bool)
        for state in states:
            covered |= (signatures & state) == signatures
        checked[mode] = dict(states=states, replays=len(states), survey_witnesses_covered=int(counts[covered].sum()))
    return checked


def survey(scene, calib, views, k, bits, assignment):
    n = len(scene['means'])
    base = scene['opacities'].new_zeros(n)
    seen = torch.zeros(n, dtype=torch.int32, device=base.device)
    candidates = []
    for t, name in enumerate(calib):
        stack = from_view(scene, views[name], k, t%16, assignment)
        stack.energy(0, base)
        before, _ = stack.blend(0)
        visible = stack.gaussian[stack.alpha*before.exp() >= VISIBLE_WEIGHT].unique()
        seen[visible] += 1
        mask, anchor, valid = stack.blockers(bits)
        candidates.append((mask[valid], anchor[valid]))
    count = np.zeros(1 << len(bits), dtype=np.int64)
    for mask, anchor in candidates:
        count += torch.bincount(mask[seen[anchor] >= MIN_VIEWS], minlength=len(count)).cpu().numpy()
    joint = np.array([int(i).bit_count() in (2, 3) for i in range(len(count))])
    return base, seen >= MIN_VIEWS, np.where(joint, count, 0)


def replay(scene, calib, views, k, assignment, states, base):
    energy = {s: torch.zeros_like(base) for s in states}
    for t, name in enumerate(calib):
        stack = from_view(scene, views[name], k, t%16, assignment)
        for state in states:
            stack.energy(state, energy[state])
    return torch.stack([base, *energy.values()]).amax(0)


def score_static(scene, views, k, test, data, lp, mask):
    metric = ImageMetrics(lp)
    packed = {n: v[mask] for n, v in scene.items()}
    for name in test:
        rgb = render(packed, views[name], k)[0]
        with Image.open(data/'images'/name) as image:
            gt = torch.as_tensor(np.array(image.convert('RGB')), device=rgb.device)
        metric.add([(rgb.permute(2, 0, 1), gt.permute(2, 0, 1))])
    return {m: float(v.mean()) for m, v in metric.per_view_scores().items()}


def stationary_depth_images(stack, bits, masks):
    images = {}
    for key, keep in masks.items():
        depth, _ = stack.arrival(sum(bits), keep)
        image = depth.new_full((640*400,), float('inf'))
        image[stack.pixel] = depth
        images[key] = image
    return images


def geometry_rows(stack, state, removed, name, ref, roi, joint, masks, bounds=None):
    rows = []
    if not roi.any():
        return rows
    target = ref[roi]
    subset = joint[roi]
    for (ratio, mode), mask in masks.items():
        pred, _ = stack.arrival(removed, mask)
        rel = (pred[roi]-target).abs()/target
        successful = rel <= .05
        row = dict(frame=name, layout=state, ratio=ratio, method=mode,
                         rays=len(rel), reached=int(torch.isfinite(rel).sum()),
                         within_5pct=int(successful.sum()), rel_capped_sum=float(rel.clamp_max(1).sum()),
                         joint_rays=int(subset.sum()), joint_reached=int(torch.isfinite(rel[subset]).sum()),
                         joint_within_5pct=int(successful[subset].sum()),
                         joint_rel_capped_sum=float(rel[subset].clamp_max(1).sum()))
        if bounds is not None:
            certified = bounds[ratio, mode][stack.pixel[roi]] <= 1.04999*target
            row.update(certified=int(certified.sum()), joint_certified=int(certified[subset].sum()),
                       false_certificates=int((certified & ~successful).sum()))
        rows.append(row)
    return rows


def evaluate_layouts(scene, views, k, test, assignment, bits, heldout, known, masks, certify=False):
    rows = []
    for t, name in enumerate(test):
        stack = from_view(scene, views[name], k, t%16, assignment)
        original, _ = stack.arrival(0)
        singles = torch.stack([stack.arrival(state)[0] for state in bits])
        bounds = stationary_depth_images(stack, bits, masks) if certify else None
        for state in heldout:
            ref, anchor = stack.arrival(state)
            gap = torch.maximum(ref*.05, ref.new_full((), .15))
            roi = (anchor >= 0) & (assignment[anchor] == 0) & known[anchor] & (original < ref-gap)
            single_reference = ((singles-ref).abs() <= gap).any(0)
            joint = roi & ~single_reference
            rows.extend(geometry_rows(stack, state, state, name, ref, roi, joint, masks, bounds))
    return rows


def summarize(rows, masks):
    groups = {}
    for r in rows:
        groups.setdefault((r['ratio'], r['method'], r['layout']), []).append(r)
    keys = ('rays', 'reached', 'within_5pct', 'rel_capped_sum', 'joint_rays',
            'joint_reached', 'joint_within_5pct', 'joint_rel_capped_sum')
    if rows and 'certified' in rows[0]:
        keys += ('certified', 'joint_certified', 'false_certificates')
    result = {}
    for ratio, method in masks:
        by_layout = {layout: {k: sum(r[k] for r in group) for k in keys}
                     for (p, m, layout), group in groups.items() if (p, m) == (ratio, method)}
        totals = {k: sum(r[k] for r in by_layout.values()) for k in keys}
        result[f'{ratio}_{method}'] = dict(**totals, layouts=by_layout)
    return result


@torch.no_grad()
def main(root, out):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    begin = clock()
    oracle = visibility_oracle()
    scene, ids, views, k, train, test, data = read(root)
    labels, bits, assignment = select_instances(ids, scene['means'])
    calib = train[::CAMERA_STRIDE]
    available, heldout = catalog(bits)
    base, known, counts = survey(scene, calib, views, k, bits, assignment)
    after_survey = clock()
    plans = replay_plans(available, bits, counts)
    checked = describe_plans(plans, counts, heldout)
    print('survey', labels, int(known.sum()), int(counts.sum()), checked, flush=True)
    masks, timing = {}, {}
    lp = LPIPS().cuda().eval()
    warm = render(scene, views[calib[0]], k)[0].permute(2, 0, 1)
    ImageMetrics(lp).add([(warm, warm)])
    for name, states in plans.items():
        start = clock()
        rank = replay(scene, calib, views, k, assignment, states, base) if states else base
        build_s = clock()-start
        for ratio in RATIOS:
            start = clock()
            mask, cert = constrained(base, rank, int(ratio*len(ids)))
            stop = clock()
            masks[ratio, name] = mask
            timing[f'{ratio}_{name}'] = dict(replay_s=build_s, select_s=stop-start,
                                            certificate=cert, count=int(mask.sum()))
        print('frozen', name, build_s, flush=True)
    torch.save(dict(masks=masks, instances=labels, calibration=calib, test=test, training_states=plans,
                    heldout_states=heldout), out/'plans.pt')
    for (ratio, name), mask in masks.items():
        start = clock()
        metrics = score_static(scene, views, k, test, data, lp, mask)
        timing[f'{ratio}_{name}'].update(metrics, test_s=clock()-start)
    static_full = score_static(scene, views, k, test, data, lp, torch.ones_like(known))
    after_static = clock()
    rows = evaluate_layouts(scene, views, k, test, assignment, bits, heldout, known, masks)
    write(out/'geometry.csv', rows)
    summary = dict(oracle=oracle, labels=labels, test_names=test, calibration=calib, heldout=heldout,
                   historically_visible=int(known.sum()),
                   survey_counts={i: int(c) for i, c in enumerate(counts) if c}, plans=checked,
                   static_full=static_full, static=timing, geometry=summarize(rows, masks),
                   survey_setup_s=after_survey-begin, static_and_fit_s=after_static-after_survey,
                   geometry_test_s=clock()-after_static, wall_s=clock()-begin)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print('done', summary['wall_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    cfg = parser.parse_args()
    main(cfg.root, cfg.output)
