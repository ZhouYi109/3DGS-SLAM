"""Candidate-specific LiDAR footprints and two-sided observation checks for E201 edits."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from lpipsPyTorch import LPIPS
from scipy.spatial import cKDTree, distance
from PIL import Image, ImageDraw

from bench import clock, load_scans, samples
from semantic_surface_trial import FIT, HEIGHT, WIDTH, as_ply, evaluate, heldout_geometry, paired_cameras
from region_trial import score_fit
from spill_trial import (
    HIT_TOL, TILE, BoundaryView, ReplacementSet, Replay, aggregate_boundary, depth_edge_views,
    edge_changes, first_hit, hit_from_weights, original_data, photo_and_depth, ray_weights,
    training_boundaries,
)

WINDOW = (365, 513)
MIN_WEIGHT = .01
MIN_BASELINE = .20
TARGETS = (36, 38)
MODES = ('local_supported', 'window_loss', 'window_supported', 'window_edges')


def project_splats(p, view, k):
    _, alpha, meta = rasterization(
        means=p[:, :3].contiguous(), quats=p[:, 3:7].contiguous(),
        scales=p[:, 7:10].contiguous(), opacities=p[:, 10].contiguous(),
        colors=torch.zeros_like(p[:, 10:11]), viewmats=view, Ks=k,
        width=WIDTH, height=HEIGHT, eps2d=.3, packed=False, tile_size=TILE,
    )
    return alpha[0, :, :, 0], meta


def splat_contribution(meta, pixels, depth, group_map, count):
    ray, ids, weight = ray_weights(meta, pixels)
    group = group_map[ids]
    valid = group >= 0
    contribution = depth.new_zeros((len(depth), count))
    keys = ray[valid]*count+group[valid]
    contribution.flatten().index_add_(0, keys, weight[valid])
    hit = hit_from_weights(meta['depths'][0, ids], ray, weight, depth)
    return contribution, hit


def group_maps(edits, replay):
    orig = torch.full((len(edits.original),), -1, dtype=torch.long, device='cuda')
    for j, rows in enumerate(edits.groups):
        orig[rows] = j
    edited = torch.full((len(replay),), -1, dtype=torch.long, device='cuda')
    edited[-len(edits.ids):] = torch.arange(len(edits.ids), device='cuda')
    return orig, edited


def lidar_edges(pixels, d):
    pairs = cKDTree(pixels).query_pairs(7, output_type='ndarray')
    i, j = pairs.T
    depth_gap = np.abs(d[i]-d[j])
    valid = depth_gap > .28 + .04*np.minimum(d[i], d[j])
    a, b = i[valid], j[valid]
    close = d[a] < d[b]
    return np.where(close, a, b), np.where(close, b, a)


@dataclass
class Observations:
    group: int
    pixels: torch.Tensor
    depth: torch.Tensor
    base: torch.Tensor
    near: np.ndarray
    far: np.ndarray
    projected: int
    max_weight: float

    def losses(self, hit):
        change = hit-self.base
        bad = torch.stack((change[:, 0].clamp_min(0), (-change[:, 1]).clamp_min(0)), dim=1)
        general = bad.mean(0)
        if not len(self.near) or not len(self.far):
            return torch.stack((general, torch.zeros_like(general)))
        paired = torch.stack((bad[self.near].mean(0), bad[self.far].mean(0))).amax(0)
        return torch.stack((torch.maximum(general, paired), paired))


@dataclass
class ScanView:
    name: str
    view: torch.Tensor
    k: torch.Tensor
    center: np.ndarray
    observations: dict

    def verify(self, scene, selected):
        seen = [self.observations[g] for g in selected if g in self.observations]
        if not seen:
            return {}
        _, meta = project_splats(scene, self.view, self.k)
        pixels = torch.cat([s.pixels for s in seen])
        depths = torch.cat([s.depth for s in seen])
        values = first_hit(meta, pixels, depths)
        scenes = values.split([len(s.depth) for s in seen])
        matrix = torch.stack([s.losses(h) for s, h in zip(seen, scenes, strict=True)])
        return {s.group:v.tolist() for s,v in zip(seen, matrix.cpu(), strict=True)}


def scan_view(name, data, original, replay, maps, count):
    image, view, k, center = data
    pixels = np.argwhere(np.isfinite(image))
    ranges = image[tuple(pixels.T)]
    if not len(ranges):
        return ScanView(name, view, k, center, {})
    xy = torch.as_tensor(pixels, device='cuda')
    z = torch.as_tensor(ranges, device='cuda')
    old_alpha, old_meta = project_splats(original, view, k)
    new_alpha, new_meta = project_splats(replay, view, k)
    old, before = splat_contribution(old_meta, xy, z, maps[0], count)
    new, after = splat_contribution(new_meta, xy, z, maps[1], count)
    y, x = xy.T
    torch.testing.assert_close(before.sum(1), old_alpha[y,x], atol=.002, rtol=.001)
    torch.testing.assert_close(after.sum(1), new_alpha[y,x], atol=.002, rtol=.001)
    support = torch.maximum(old,new).cpu().numpy()
    a, b = lidar_edges(pixels, ranges)
    found = {}
    for j in np.flatnonzero(support.max(0) >= MIN_WEIGHT):
        influence = support[:, j]
        touched = influence >= MIN_WEIGHT
        use_edge = touched[a] | touched[b]
        near, far = np.unique(a[use_edge]), np.unique(b[use_edge])
        available = np.union1d(np.union1d(np.flatnonzero(touched), near), far)
        found[int(j)] = Observations(int(j), xy[available], z[available], before[available],
                                     np.searchsorted(available, near), np.searchsorted(available, far),
                                     int(touched.sum()), float(influence.max()))
    return ScanView(name, view, k, center, found)


def collect(names, data, root, views, k, edits, scenes, audit=True):
    start = clock()
    cameras = paired_cameras(data, names, views, k)
    points = load_scans(data, root/'FAST-LIVO2/runs', set(names))
    intr = k[0].cpu().numpy()
    result = []
    for n in names:
        fast, lm = cameras[n]
        z = samples(points[n], fast, intr, (WIDTH, HEIGHT))
        result.append(scan_view(n, (z, views[n], k, lm[:3, 3]),
                                edits.original, *scenes, len(edits.ids)))
    discovery = clock()-start
    if not audit:
        return result, [], dict(discovery_s=discovery, check_s=0.)
    counterfactual = []
    for group in edits.ids:
        g, _ = edits.make([group])
        for frame in result:
            evidence = frame.observations.get(group)
            if evidence is None:
                continue
            loss, edge_loss = frame.verify(g, [group])[group]
            counterfactual.append(dict(group=group, frame=frame.name,
                projected=evidence.projected, near_rays=len(evidence.near), far_rays=len(evidence.far),
                max_weight=evidence.max_weight, added_front=loss[0], lost_hit=loss[1],
                edge_added_front=edge_loss[0], edge_lost_hit=edge_loss[1]))
    return result, counterfactual, dict(discovery_s=discovery, check_s=clock()-start-discovery)


def decision(rows, scans, ids):
    centers = {v.name:v.center for v in scans}
    report = {}
    for g in ids:
        active = [row for row in rows if row['group'] == g]
        paired = [row for row in active if row['near_rays'] and row['far_rays']]
        positions = [centers[row['frame']] for row in paired]
        span = float(distance.pdist(positions).max()) if len(positions) >= 2 else 0.
        strongest = max(active, key=lambda row:max(row['added_front'], row['lost_hit']), default=None)
        max_loss = max(strongest['added_front'], strongest['lost_hit']) if strongest else 0.
        edge = max(paired, key=lambda row:max(row['edge_added_front'], row['edge_lost_hit']), default=None)
        edge_loss = max(edge['edge_added_front'], edge['edge_lost_hit']) if edge else 0.
        report[g] = dict(views=len(active), edge_views=len(paired), baseline_m=span,
                         projected_rays=sum(r['projected'] for r in active),
                         near_rays=sum(r['near_rays'] for r in paired),
                         far_rays=sum(r['far_rays'] for r in paired),
                         enough=span >= MIN_BASELINE,
                         max_loss=max_loss, worst=strongest, harmful=max_loss > HIT_TOL,
                         edge_loss=edge_loss, edge_worst=edge, edge_harmful=edge_loss > HIT_TOL)
    return report


class ProjectedReplay(Replay):
    def __init__(self, edits, photo, silhouette, base, scan_views, edge_only, cap):
        super().__init__(edits, photo, silhouette, *base, ([], []), 'spill', cap)
        self.scan_views = scan_views
        self.edge_only = edge_only
        self.candidate_view_renders = 0
        self.rejected_projected = 0
        self.final_worst = {}

    def verify(self, block):
        if not super().verify(block):
            return False
        selected = self.selected+block
        p, _ = self.edits.make(selected)
        worst = {j:0. for j in selected}
        for camera in self.scan_views:
            values = camera.verify(p, selected)
            self.candidate_view_renders += bool(values)
            for j, loss in values.items():
                worst[j] = max(*loss[int(self.edge_only)], worst[j])
            if max(worst.values(), default=0.) > HIT_TOL:
                self.rejected_projected += 1
                return False
        self.final_worst = worst
        return True


def status(j, stats, mode, selection):
    harm = 'edge_harmful' if mode == 'window_edges' else 'harmful'
    if stats[j][harm]:
        return 'measured_loss'
    if mode != 'window_loss' and not stats[j]['enough']:
        return 'insufficient_two_sided_support'
    if j in selection:
        return 'accepted'
    return 'batch_rejected'


def run_mode(mode, edits, photos, silhouettes, bases, scopes, audited, out, targets=TARGETS):
    start = clock()
    scans = scopes[mode]
    report = audited[mode]
    candidates = [j for j in edits.ids if status(j, report, mode, []) == 'batch_rejected']
    engine = ProjectedReplay(edits, photos, silhouettes, bases, scans, mode == 'window_edges', 128)
    engine.visit(candidates)
    scene, semantic = edits.make(engine.selected)
    ready = clock()
    as_ply(out/f'{mode}.ply', scene)
    counts = {j:status(j, report, mode, engine.selected) for j in edits.ids}
    result = dict(selected=engine.selected, count=len(scene), removed=len(edits.original)-len(scene),
                  check_s=ready-start, replay_export_s=clock()-start,
                  fit_checks=engine.fit_checks, silhouette_checks=engine.boundary_checks,
                  projected_renders=engine.candidate_view_renders, rejected_fit=engine.rejected_fit,
                  rejected_spill=engine.rejected_spill, rejected_projected=engine.rejected_projected,
                  hit_cap=engine.fit_checks>=engine.cap,
                  dispositions=counts, worst_projected=engine.final_worst,
                  reason_counts={key:list(counts.values()).count(key) for key in sorted(set(counts.values()))},
                  targets={j:dict(reason=counts[j], **report[j]) for j in targets})
    print(mode, {k:result[k] for k in ('count','removed','replay_export_s','reason_counts','targets')}, flush=True)
    return (scene, semantic), result


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def geometry_coverage(cams, base, p, s):
    results = edge_changes(cams, base, p, s)
    worst = max((v['lost_hit'] for v in results.values()), default=0.)
    return dict(frames=results, max_loss=worst,
                rays=sum(x['rays'] for x in results.values()))


def gallery(path, raw):
    keys = sorted(set(raw['local_supported']).intersection(raw['window_supported']))
    headings = ('Reference', '12 cameras', 'Extended, loss only', 'Extended, supported', 'Extended, edge only')
    canvas = Image.new('RGB', (320*len(headings), 218*len(keys)), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for row, name in enumerate(keys):
        images = (raw['local_supported'][name][2], *[raw[m][name][0] for m in MODES])
        for col, im in enumerate(images):
            canvas.paste(Image.fromarray(im).resize((320,200)), (320*col,218*row))
            draw.text((320*col+4,218*row+202), f'{name}  {headings[col]}', fill='white')
    canvas.save(path, quality=92)


@torch.no_grad()
def main(ref, out, audit_only, modes=MODES):
    torch.set_num_threads(2)
    root = Path.home()/'remotecode-bit'
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    begin = clock()
    p, s, views, k, train, tests, data, info, groups, replacement, semantic, cross = original_data(root, ref)
    edits = ReplacementSet(p, s, groups, replacement, semantic, cross)
    all_scene = edits.make(edits.ids)[0]
    calibration = all_scene, group_maps(edits, all_scene)
    additional = [n for n in train if WINDOW[0] <= int(Path(n).stem) <= WINDOW[1] and n not in FIT]
    assert not set((*FIT,*additional)).intersection(tests)
    loading = clock()-begin
    first, observed, local_time = collect(FIT, data, root, views, k, edits, calibration)
    more, extra, extra_time = collect(additional, data, root, views, k, edits, calibration)
    short = decision(observed, first, edits.ids)
    wide = decision(observed+extra, first+more, edits.ids)
    write_csv(out/'training-evidence.csv', observed+extra)
    summary = dict(read_s=loading, projection_and_checks=dict(local=local_time, additional=extra_time),
                   candidate_pool=len(edits.ids), cameras_local=list(FIT), cameras_additional=additional,
                   min_baseline=MIN_BASELINE, min_weight=MIN_WEIGHT, hit_tol=HIT_TOL,
                   local=short, extended=wide)
    for tag, decisions in (('local',short),('extended',wide)):
        print(tag, 'harmful', sum(v['harmful'] for v in decisions.values()),
              'supported', sum(v['enough'] for v in decisions.values()),
              'targets', {j:decisions[j] for j in TARGETS}, flush=True)
    if audit_only:
        summary['wall_s'] = clock()-begin
        (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
        return
    fit_start = clock()
    photos = photo_and_depth(data, root, views, k, FIT, info['box'])
    silhouettes = training_boundaries(root, data, views, k, train)
    bases = score_fit(photos, p, False), [cam.render(p, s, check=True) for cam in silhouettes]
    setup = clock()-fit_start
    scopes = {mode:first if mode == 'local_supported' else first+more for mode in MODES}
    audited = {mode:short if mode == 'local_supported' else wide for mode in MODES}
    variants, results = {}, {}
    for mode in modes:
        variants[mode], results[mode] = run_mode(mode, edits, photos, silhouettes, bases, scopes, audited, out)
    # The holdout scans and annotations are opened after all maps have been frozen.
    test_start = clock()
    masks, planes, plane_scans = heldout_geometry(data, views, k, tests, info['box'], root/'FlashSplat/runs/E052')
    heldout = [BoundaryView(n, r, z, views[n], k) for n,(r,z,_,_) in masks.items()]
    base_testing = [cam.render(p, s, check=True) for cam in heldout]
    edge_names = [n for n in tests if 371 <= int(Path(n).stem) <= 515]
    donors = p[np.concatenate(groups), :3].cpu().numpy()
    geometry = depth_edge_views(data, root, views, k, edge_names, donors)
    geo_base = [cam.render(p, s, check=True) for cam in geometry]
    lp = LPIPS().cuda().eval()
    test_setup = clock()-test_start
    pictures = {}
    for mode in modes:
        start = clock()
        scene, sem = variants[mode]
        metrics, pictures[mode] = evaluate(scene, sem, views, k, tests, data, lp, masks, planes, out, mode)
        metrics['holdout_boundary'] = aggregate_boundary(heldout, base_testing, scene, sem)
        metrics['holdout_depth_edges'] = geometry_coverage(geometry, geo_base, scene, sem)
        test_s = clock()-start
        evidence_s = sum(local_time.values())
        if mode != 'local_supported':
            evidence_s += sum(extra_time.values())
        result = results[mode]
        result.update(metrics, evidence_s=evidence_s, test_s=test_s,
                      train_s=evidence_s+result['replay_export_s'],
                      total_s=loading+setup+evidence_s+result['replay_export_s']+test_setup+test_s)
        print('test', mode, metrics['PSNR'], metrics['holdout_depth_edges'], flush=True)
    if len(modes) > 1:
        gallery(out/'comparison.jpg', pictures)
    summary.update(results=results, fit_setup_s=setup, test_setup_s=test_setup,
                   test_frames=len(tests), plane_scans=plane_scans, wall_s=clock()-begin)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exp')
    parser.add_argument('--ref', type=Path, default=Path('runs/E201'))
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--mode', choices=MODES)
    args = parser.parse_args()
    main(args.ref, Path('runs')/args.exp, args.audit_only, (args.mode,) if args.mode else MODES)
