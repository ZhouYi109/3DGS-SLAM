"""Matched-coverage surface update pilot with independent synthetic depth."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree


WIDTH, HEIGHT, FOCAL = 160, 120, 161.0
SIZE = WIDTH * HEIGHT
MARGIN = .012
VOXEL = .014
TOLERANCES = (.010, .015, .020)
COVERAGES = (.05, .10, .15, .20, .25, .30, .40, .50)
METHODS = ('ray_threshold', 'local_refine', 'surface_evidence')
PIXELS = np.stack(np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT)), -1).reshape(-1, 2)
CENTER = (np.asarray([WIDTH, HEIGHT]) - 1) / 2
RAYS = np.column_stack(((PIXELS - CENTER) / FOCAL, np.ones(SIZE)))
SPLAT_OFFSETS = np.array([(x, y) for x in range(-1, 2) for y in range(-1, 2)])


@dataclass(frozen=True)
class Camera:
    origin: np.ndarray
    axes: np.ndarray
    focal: float | np.ndarray = FOCAL
    center: np.ndarray | None = None

    def project(self, xyz):
        cam = (xyz - self.origin) @ self.axes
        center = CENTER if self.center is None else self.center
        return cam[:, :2] / cam[:, 2, None] * self.focal + center, cam[:, 2]

    def backproject(self, depth):
        center = CENTER if self.center is None else self.center
        rays = np.column_stack(((PIXELS - center) / self.focal, np.ones(SIZE)))
        return (rays * depth[:, None]) @ self.axes.T + self.origin


def camera(angle, elevation, radius=1.48):
    angle, elevation = np.deg2rad([angle, elevation])
    target = np.array([0., 0., .085])
    origin = target + radius * np.array([
        np.cos(angle) * np.cos(elevation), np.sin(angle) * np.cos(elevation), np.sin(elevation),
    ])
    forward = (target - origin) / radius
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    return Camera(origin, np.column_stack((right, np.cross(forward, right), forward)))


def yaw(degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


@dataclass(frozen=True)
class Body:
    center: tuple
    half: tuple
    angle: float
    kind: str = 'box'

    def depth(self, view, directions):
        rotation = yaw(self.angle)
        origin = (view.origin - self.center) @ rotation
        rays = directions @ rotation
        half = np.asarray(self.half)
        if self.kind == 'ellipsoid':
            rays, origin = rays / half, origin / half
            a = np.einsum('ij,ij->i', rays, rays)
            b = rays @ origin
            discr = b * b - a * (origin @ origin - 1)
            t = (-b - np.sqrt(np.maximum(0., discr))) / a
            return np.where((discr >= 0) & (t > 0), t, np.inf)
        # Nearly parallel rays stay on the same side of a slab over this scene.
        rays = np.where(np.abs(rays) > 1.e-12, rays, 1.e-12)
        a, b = (-half - origin) / rays, (half - origin) / rays
        near = np.minimum(a, b).max(axis=1)
        far = np.maximum(a, b).min(axis=1)
        return np.where((far >= near) & (near > 0), near, np.inf)


def layout(name):
    table = Body((0., 0., -.025), (.73, .52, .025), 0.)
    if name == 'side_by_side':
        old = [Body((-.22, -.10, .07), (.15, .12, .07), -6.),
               Body((.12, -.09, .11), (.13, .105, .11), 8.),
               Body((-.04, .255, .045), (.17, .095, .045), 0.)]
        new = [Body((-.36, .14, .07), old[0].half, 30.),
               Body((.33, -.22, .11), old[1].half, -25.), old[2]]
    elif name == 'book_and_rounded':
        old = [Body((-.10, -.12, .024), (.20, .13, .024), 10.),
               Body((.23, -.06, .125), (.10, .09, .125), 0., 'ellipsoid'),
               Body((-.20, .235, .09), (.14, .10, .09), -12.)]
        new = [Body((.33, .20, .024), old[0].half, -30.),
               Body((.14, -.16, .125), old[1].half, 0., 'ellipsoid'), old[2]]
    else:
        old = [Body((-.12, -.14, .135), (.155, .105, .135), -18.),
               Body((.045, .075, .065), (.12, .075, .065), 21.),
               Body((.33, -.045, .05), (.125, .13, .05), -8.)]
        new = [Body((-.29, .17, .135), old[0].half, 17.),
               Body((-.015, -.26, .065), old[1].half, 83.), old[2]]
    return [table, *old], [table, *new]


def clean_depth(bodies, view):
    directions = RAYS @ view.axes.T
    depth = np.stack([body.depth(view, directions) for body in bodies])
    return depth.min(axis=0), depth.argmin(axis=0)


def observed_depth(bodies, view, rng, mixing):
    clean, labels = clean_depth(bodies, view)
    depths = clean.reshape(HEIGHT, WIDTH)
    alternatives = np.stack([
        np.roll(depths, step, axis).ravel() for axis in (0, 1) for step in (-1, 1)
    ])
    nearby = np.isfinite(alternatives) & np.isfinite(clean)
    diff = np.subtract(alternatives, clean, where=nearby, out=np.zeros_like(alternatives))
    edge = ((np.abs(diff) > .024) & (np.abs(diff) < .50)).any(axis=0)
    eligible = (np.abs(diff) > .024) & (np.abs(diff) < .50)
    direction = np.argmax(rng.random(diff.shape) * eligible, axis=0)
    mixed = edge & (rng.random(SIZE) < mixing)
    depth = clean.copy()
    depth[mixed] += diff[direction[mixed], np.flatnonzero(mixed)] * rng.uniform(.22, .73, mixed.sum())
    valid = np.isfinite(depth)
    depth[valid] += rng.normal(0., .0016 + .0011 * depth[valid] ** 2)
    depth[rng.random(SIZE) < (.015 + .055 * edge)] = np.inf
    return depth, labels


def voxel_keys(xyz, labels, spacing):
    return np.column_stack((np.floor(xyz / spacing).astype(np.int32), labels))


def pool(xyz, labels, spacing):
    keys, inverse, count = np.unique(voxel_keys(xyz, labels, spacing), axis=0,
                                     return_inverse=True, return_counts=True)
    means = np.column_stack([np.bincount(inverse, weights=v) / count for v in xyz.T])
    return means, keys[:, -1], inverse, count


def initial_map(bodies, after, seed, angles):
    rng = np.random.default_rng(seed)
    points, labels = [], []
    for angle, elevation in angles:
        view = camera(angle, elevation)
        depth, ids = observed_depth(bodies, view, rng, mixing=.07)
        valid = np.isfinite(depth)
        points.append(view.backproject(np.where(valid, depth, 0.))[valid])
        labels.append(ids[valid])
    xyz, ids, _, _ = pool(np.concatenate(points), np.concatenate(labels), .007)
    original = xyz.copy()
    for key, (source, target) in enumerate(zip(bodies, after, strict=True)):
        if source != target:
            part = ids == key
            xyz[part] = (xyz[part] - source.center) @ yaw(source.angle) @ yaw(target.angle).T + target.center
    return xyz, original


class Projection:
    def __init__(self, view, xyz):
        pixels, z = view.project(xyz)
        center = np.rint(pixels).astype(int)
        stencil = center[:, None] + SPLAT_OFFSETS
        valid = ((stencil >= 0) & (stencil < [WIDTH, HEIGHT])).all(axis=2)
        valid &= ((stencil - pixels[:, None]) ** 2).sum(2) <= 1.30 ** 2
        point, neighbor = np.nonzero(valid & (z[:, None] > 0))
        x, y = stencil[point, neighbor].T
        self.pixel = y * WIDTH + x
        self.point = point
        self.depth = z[point]

    def render(self, mask=None):
        depth = np.full(SIZE, np.inf)
        if mask is None:
            np.minimum.at(depth, self.pixel, self.depth)
        else:
            active = mask[self.point]
            np.minimum.at(depth, self.pixel[active], self.depth[active])
        return depth


def ray_samples(view, points, depth):
    image, z = view.project(points)
    pix = np.rint(image).astype(int)
    inside = ((pix >= 0) & (pix < [WIDTH, HEIGHT])).all(axis=1) & (z > 0)
    x, y = np.clip(pix, 0, [WIDTH - 1, HEIGHT - 1]).T
    ix = y * WIDTH + x
    sensor = depth[ix]
    valid = inside & np.isfinite(sensor)
    residual = np.where(valid, sensor - z, 0.)
    minimum = minimum_filter(depth.reshape(HEIGHT, WIDTH), size=3).ravel()[ix]
    finite = np.isfinite(depth)
    maximum = maximum_filter(np.where(finite, depth, -np.inf).reshape(HEIGHT, WIDTH), size=3).ravel()[ix]
    smooth = (maximum - minimum) < .022
    return residual, valid & smooth


def refine_patch_centers(centers, ids, xyz, labels):
    """Fit a trimmed local plane to same-instance backprojected measurements."""
    result = centers.copy()
    for instance in np.unique(ids):
        samples, part = xyz[labels == instance], np.flatnonzero(ids == instance)
        if len(samples) < 12:
            continue
        distances, neighbors = cKDTree(samples).query(centers[part], k=12)
        nearest = samples[neighbors]
        centroid = nearest.mean(axis=1)
        centered = nearest - centroid[:, None]
        _, vectors = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
        normal = vectors[:, :, 0]
        offset = np.median(np.einsum('ijk,ik->ij', centered, normal), axis=1)
        shift = offset - np.einsum('ij,ij->i', centers[part] - centroid, normal)
        valid = (distances[:, -1] <= .028) & (np.abs(shift) <= .009)
        result[part] += normal * (shift * valid)[:, None]
    return result


def proposals(old, frames):
    old_free, old_safe, old_hits = [], [], []
    xyz, labels, gaps, views = [], [], [], []
    for i, (view, depth, ids) in enumerate(frames):
        residual, smooth = ray_samples(view, old, depth)
        old_free.append(np.maximum(residual, 0.))
        old_safe.append(smooth & (residual > MARGIN))
        old_hits.append(smooth & (np.abs(residual) <= MARGIN))
        predicted = Projection(view, old).render()
        valid = np.isfinite(depth)
        delta = np.abs(np.subtract(predicted, depth, out=np.zeros(SIZE), where=valid))
        active = valid & (delta > MARGIN)
        xyz.append(view.backproject(np.where(valid, depth, 0.))[active])
        labels.append(ids[active])
        gaps.append(np.minimum(delta[active], .060))
        views.append(np.full(active.sum(), 1 << i, dtype=np.int32))
    xyz, labels = np.concatenate(xyz), np.concatenate(labels)
    raw, added_ids, inverse, count = pool(xyz, labels, VOXEL)
    raw_peak = np.zeros(len(raw))
    np.maximum.at(raw_peak, inverse, np.concatenate(gaps))
    seen = np.zeros(len(raw), dtype=np.int32)
    np.bitwise_or.at(seen, inverse, np.concatenate(views))
    distinct = np.array([i.bit_count() for i in range(1 << len(frames))])[seen]
    fitted = refine_patch_centers(raw, added_ids, xyz, labels)
    return raw, fitted, raw_peak, distinct, np.array(old_free), np.array(old_safe), np.array(old_hits)


def score_updates(old, frames):
    raw, fitted, raw_peak, seen, free, safe, old_hits = proposals(old, frames)
    peak = np.minimum(free.max(axis=0), .060)
    old_basic = np.maximum(0., peak - MARGIN) / MARGIN
    new_basic = np.maximum(0., raw_peak - MARGIN) / MARGIN
    old_local = old_basic * np.sqrt((free > MARGIN).sum(axis=0))
    new_local = new_basic * np.sqrt(seen)

    trusted, contradicts = [], []
    for view, depth, _ in frames:
        residual, smooth = ray_samples(view, fitted, depth)
        trusted.append(smooth & (np.abs(residual) <= MARGIN))
        contradicts.append(smooth & (residual > MARGIN))
    trusted, contradicts = np.sum(trusted, axis=0), np.sum(contradicts, axis=0)
    # Occluded or invalid measurements supply no vote in either direction.
    safe_size = (np.minimum(free, .036) * safe).sum(axis=0) / .036
    old_evidence = safe_size / (1. + old_hits.sum(axis=0))
    new_evidence = trusted / (1. + contradicts) * (.5 + np.minimum(raw_peak, .036) / .072)
    return {
        'ray_threshold': (raw, old_basic, new_basic),
        'local_refine': (fitted, old_local, new_local),
        'surface_evidence': (fitted, old_evidence, new_evidence),
    }


def score_curve(old, added, drop_score, add_score, evaluation):
    initial_n = len(old)
    scores = np.r_[drop_score, add_score]
    order = np.argsort(-scores, kind='stable')
    order = order[scores[order] > 0.]
    lengths = np.unique(np.r_[0, np.rint(np.linspace(0, len(order), 51)).astype(int)])
    ranks = np.full(len(scores), len(order) + 1)
    ranks[order] = np.arange(len(order))
    all_points = np.concatenate((old, added))
    stacks = [(Projection(view, all_points), truth, baseline, valid)
              for view, truth, baseline, valid in evaluation]
    reports = []
    for n in lengths:
        mask = np.r_[ranks[:initial_n] >= n, ranks[initial_n:] < n]
        total = np.zeros((len(TOLERANCES), 7), dtype=np.int64)
        for proj, truth, baseline, valid in stacks:
            prediction = proj.render(mask)[valid]
            z = truth[valid]
            base_error = np.abs(baseline[valid] - z)
            error = np.abs(prediction - z)
            for row, tol in zip(total, TOLERANCES, strict=True):
                good, now_good = base_error <= tol, error <= tol
                row += (len(z), np.count_nonzero(good), np.count_nonzero(now_good),
                        np.count_nonzero(~good & now_good), np.count_nonzero(good & ~now_good),
                        np.count_nonzero(~good), np.count_nonzero(~np.isfinite(prediction)))
        reports.extend(dict(tolerance_mm=round(tol * 1000), actions=int(n), rays=int(row[0]),
                            initial_correct=int(row[1]), correct=int(row[2]), repaired=int(row[3]),
                            false_edit=int(row[4]), eligible=int(row[5]), missing=int(row[6]))
                       for row, tol in zip(total, TOLERANCES, strict=True))
    return reports


def match_coverage(rows):
    matched = []
    for tol in TOLERANCES:
        group = [r for r in rows if r['tolerance_mm'] == round(tol * 1000)]
        if not group:
            continue
        front, last = [], -1
        for row in group:
            if row['repaired'] > last:
                front.append(row)
                last = row['repaired']
        count = front[0]['eligible']
        for coverage in COVERAGES:
            desired = count * coverage
            if not count or desired > last:
                continue
            idx = next(i for i, row in enumerate(front) if row['repaired'] >= desired)
            lo, hi = front[idx - 1], front[idx]
            weight = (desired - lo['repaired']) / (hi['repaired'] - lo['repaired'])
            values = {key: (1. - weight) * lo[key] + weight * hi[key] for key in ('actions', 'false_edit')}
            matched.append(dict(tolerance_mm=round(tol * 1000), coverage=coverage, eligible=count,
                                repaired=desired, initial_correct=hi['initial_correct'], **values))
    return matched


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        if not rows:
            return
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    rows, matched, scenes = [], [], []
    for name, seed, rotation, mixing in (
        ('side_by_side', 25701, 0, .26),
        ('book_and_rounded', 25702, 26, .26),
        ('deep_occlusion', 25703, -24, .16),
    ):
        old_layout, new_layout = layout(name)
        # The 3-frame subset is a prefix of the 5-frame sequence.
        capture = [(v + rotation, e) for v, e in [(5, 32), (65, 32), (-57, 36), (35, 52), (-32, 45)]]
        history = [(v + rotation, e) for v, e in [(-90, 37), (-58, 49), (-30, 31), (-7, 51),
                                                   (24, 34), (49, 49), (75, 32), (108, 40)]]
        heldout = [(v + rotation, e) for v, e in [(-74, 30), (-44, 40), (-13, 29), (19, 33),
                                                    (50, 31), (85, 38), (121, 35), (-111, 44)]]
        assert len(set(history + capture + heldout)) == len(history + capture + heldout)
        initial, before = initial_map(old_layout, new_layout, seed, history)
        rng = np.random.default_rng(seed + 500)
        frames = [(cam, *observed_depth(new_layout, cam, rng, mixing))
                  for cam in (camera(a, e) for a, e in capture)]
        evaluation = []
        for a, e in heldout:
            cam = camera(a, e)
            gt, _ = clean_depth(new_layout, cam)
            reference = Projection(cam, initial).render()
            # Score all valid post-change surfaces within the view, including
            # static surfaces outside the changed object footprints.
            evaluation.append((cam, gt, reference, np.isfinite(gt)))
        scenes.append(dict(scene=name, initial_points=len(initial), history=history,
                           capture=capture, heldout=heldout, edge_mixing=mixing))
        stored = dict(old_points=before, transported_points=initial)
        for count in (3, 5):
            t = perf_counter()
            arms = score_updates(initial, frames[:count])
            prepare = perf_counter() - t
            for method, (added, drop, insert) in arms.items():
                t = perf_counter()
                curve = score_curve(initial, added, drop, insert, evaluation)
                test = perf_counter() - t
                meta = dict(scene=name, frames=count, method=method)
                rows.extend({**meta, **row} for row in curve)
                matched.extend({**meta, **row} for row in match_coverage(curve))
                print(name, count, method, 'shared_prepare_s', round(prepare, 3),
                      'sweep_test_s', round(test, 3), flush=True)
                stored[f'{count}_{method}_add'] = added
                stored[f'{count}_{method}_drop_score'] = drop
                stored[f'{count}_{method}_add_score'] = insert
        np.savez_compressed(out / f'{name}.npz', **stored)
    write_csv(out / 'curves.csv', rows)
    write_csv(out / 'matched.csv', matched)
    summary = dict(kind='analytic depth, CPU surfel proxy', scene_protocol=scenes,
                   tolerances_mm=[round(t * 1000) for t in TOLERANCES],
                   fixed_coverages=COVERAGES, wall_s=perf_counter() - start)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
