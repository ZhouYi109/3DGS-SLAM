"""Matched replay of E201 edits with boundary and first-hit mass controls."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from lpipsPyTorch import LPIPS
from PIL import Image, ImageDraw
from plyfile import PlyData
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree

from bench import clock, load_scans, samples
from exposure_test import read
from marginal import prefix
from region_trial import FIT_TOL, score_fit
from semantic_surface_trial import (
    FIT, HEIGHT, WIDTH, Frame, as_ply, evaluate, heldout_geometry, image, in_box,
    lm_points, pack, paired_cameras,
)

# Absolute increases in mean composited mass. Set before the holdout evaluation.
SPILL_TOL = .0025
HIT_TOL = .005
TILE = 16
REPLAY_ORDER = ('geometry', 'labels', 'spill', 'joint')
SCAN_ROOT = Path('../FAST-LIVO2/runs')


def original_data(root, ref):
    scene, _, views, k, train, tests, data = read(root)
    original = pack(scene)
    alpha = original[:, 10].cpu().numpy()
    raw = np.load(root/'FlashSplat/runs/E052/instance_opacity.npy') / np.maximum(alpha[:, None], 1e-5)
    base_colors = torch.as_tensor(raw, device='cuda')
    info = json.loads((ref/'summary.json').read_text())
    saved = np.load(ref/'geometry-provenance.npz')
    keep, source = saved['kept'], saved['source']
    groups = np.split(source, saved['boundaries'][:-1])
    assert len(np.unique(np.r_[keep, source])) == len(original)
    assert len(keep)+len(source) == len(original)
    vertices = PlyData.read(ref/'geometry.ply')['vertex'].data
    assert len(vertices) == len(keep)+len(groups) == info['results']['geometry']['kept']

    def fields(names):
        return np.stack([vertices[n][len(keep):] for n in names], axis=1)

    def indexed(prefix, n):
        return fields([f'{prefix}_{i}' for i in range(n)])

    xyz = fields('xyz')
    quat = indexed('rot', 4)
    scale = np.exp(indexed('scale', 3))
    opacity = 1/(1+np.exp(-fields(['opacity'])))
    sh = np.concatenate((indexed('f_dc', 3)[:, None],
                         indexed('f_rest', 45).reshape(-1, 3, 15).transpose(0, 2, 1)), axis=1)
    replacements = torch.as_tensor(np.column_stack((xyz, quat, scale, opacity, sh.reshape(-1, 48))),
                                   device='cuda')
    colors = torch.as_tensor(saved['semantic'][len(keep):], device='cuda')
    torch.testing.assert_close(torch.as_tensor(saved['semantic'][:len(keep)], device='cuda'),
                               base_colors[keep], rtol=0, atol=0)
    return (original, base_colors, views, k, train, tests, data, info,
            groups, replacements, colors, saved['cross'])


class ReplacementSet:
    def __init__(self, original, colors, groups, replacements, semantic, cross):
        self.original = original
        self.colors = colors
        self.groups = groups
        self.replacements = replacements
        self.replacement_colors = semantic
        self.cross = cross
        self.ids = list(range(len(groups)))
        self.decrease = np.array([len(g)-1 for g in groups])

    def make(self, selected):
        if not selected:
            return self.original, self.colors
        keep = torch.ones(len(self.original), dtype=torch.bool, device='cuda')
        keep[np.concatenate([self.groups[i] for i in selected])] = False
        p = torch.cat((self.original[keep], self.replacements[selected]))
        s = torch.cat((self.colors[keep], self.replacement_colors[selected]))
        assert len(p) == len(self.original) - self.decrease[selected].sum()
        return p, s


def masks_from_polygons(polygons):
    layers = []
    for polygon in polygons:
        layer = Image.new('1', (WIDTH, HEIGHT))
        ImageDraw.Draw(layer).polygon([tuple(x) for x in polygon], fill=True)
        layers.append(np.array(layer))
    a, b = layers
    return (a & ~b).astype(np.uint8) + 2*(b & ~a)


def ray_samples(reference, lidar):
    car = np.stack([reference == i for i in (1, 2)])
    distance = np.stack([distance_transform_edt(~m) for m in car])
    stripe = np.stack([binary_erosion(car[j]) & (distance[1-j] <= 12) for j in (0, 1)])
    y, x = np.where(np.isfinite(lidar) & (reference > 0))
    ids = reference[y, x]
    ranges = lidar[y, x]
    ij = cKDTree(np.column_stack((y, x))).query_pairs(7, output_type='ndarray')
    i, j = ij.T
    jump = np.abs(ranges[i]-ranges[j]) > .28 + .04*np.minimum(ranges[i], ranges[j])
    same = np.unique(ij[jump & (ids[i] == ids[j])])
    near = np.flatnonzero(stripe.any(0)[y, x])
    chosen = np.union1d(near, same)
    # The cap bounds the sparse raster workload and always preserves both sources.
    if len(chosen) > 768:
        chosen = chosen[np.linspace(0, len(chosen)-1, 768).round().astype(int)]
    return stripe, np.column_stack((y[chosen], x[chosen])), ranges[chosen], np.isin(chosen, same)


def ray_weights(meta, pixels):
    """Return front-to-back composited weights with integer ray and splat IDs."""
    ids = meta['flatten_ids'].long()
    offsets = meta['isect_offsets'].flatten().long()
    lengths = torch.diff(offsets, append=offsets.new_tensor([len(ids)]))
    y, x = pixels.T
    tiles = (y//TILE)*(WIDTH//TILE)+x//TILE
    count = lengths[tiles]
    starts = count.cumsum(0)-count
    ray = torch.repeat_interleave(torch.arange(len(y), device=y.device), count)
    entry = torch.arange(len(ray), device=y.device) + (offsets[tiles]-starts)[ray]
    g = ids[entry]
    dx = x[ray]+.5-meta['means2d'][0, g, 0]
    dy = y[ray]+.5-meta['means2d'][0, g, 1]
    a, b, c = meta['conics'][0, g].T
    q = .5*(a*dx.square()+c*dy.square())+b*dx*dy
    alpha = (meta['opacities'][0, g]*(-q).exp()).clamp_max(.999)
    valid = (q >= 0) & (alpha >= 1/255)
    ray, alpha, g = ray[valid], alpha[valid], g[valid]
    if not len(ray):
        return ray, g, alpha
    logt = torch.log1p(-alpha)
    log_front = prefix(logt, ray)
    alive = log_front+logt > math.log(.0001)
    return ray, g, log_front.exp()*alpha*alive


def hit_from_weights(z, ray, weight, depth):
    hit = depth.new_zeros((len(depth), 3))
    band = .04 + .025*depth[ray]
    dz = z-depth[ray]
    layer = (dz >= -band).long()+(dz > band).long()
    hit.flatten().index_add_(0, ray*3+layer, weight)
    return hit


def first_hit(meta, pixels, depth):
    """Accumulate depth-stratified alpha on the selected rays in gsplat tile order."""
    ray, g, weight = ray_weights(meta, pixels)
    return hit_from_weights(meta['depths'][0, g], ray, weight, depth)


class BoundaryView:
    def __init__(self, name, reference, lidar, view, k):
        masks, yx, depth, same = ray_samples(reference, lidar)
        self.name = name
        self.view = view
        self.k = k
        self.masks = torch.as_tensor(masks, device='cuda')
        self.pixels = torch.as_tensor(yx, device='cuda')
        self.depth = torch.as_tensor(depth, device='cuda')
        self.same = torch.as_tensor(same, device='cuda')
        self.support = dict(side_pixels=masks.sum((1, 2)).tolist(), rays=len(yx),
                            same_instance_depth_jump=int(same.sum()))
        assert masks.any() and len(yx)

    def composite(self, p, semantic, check):
        mass, alpha, meta = rasterization(
            means=p[:, :3].contiguous(), quats=p[:, 3:7].contiguous(),
            scales=p[:, 7:10].contiguous(), opacities=p[:, 10].contiguous(),
            colors=semantic.clamp(0, 1).contiguous(), viewmats=self.view, Ks=self.k,
            width=WIDTH, height=HEIGHT, eps2d=.3, packed=False, tile_size=TILE)
        hit = first_hit(meta, self.pixels, self.depth)
        if check:
            y, x = self.pixels.T
            # Check the same sparse rays against gsplat's actual compositor alpha.
            torch.testing.assert_close(hit.sum(1), alpha[0, y, x, 0], atol=.002, rtol=.001)
        return mass, hit

    def render(self, p, semantic, check=False):
        mass, hit = self.composite(p, semantic, check)
        side = []
        for i, mask in enumerate(self.masks):
            own_and_other = mass[0, mask][:, [i, 1-i]]
            side.append(own_and_other)
        return side, hit

    @staticmethod
    def deltas(now, old):
        measurements = []
        for new, original in zip(now[0], old[0], strict=True):
            if not len(new):
                measurements.append(now[1].new_zeros(2))
                continue
            diff = new-original
            measurements.append(torch.stack(((-diff[:,0]).clamp_min(0).mean(),
                                               diff[:,1].clamp_min(0).mean())))
        change = now[1]-old[1]
        geometry = torch.stack((change[:, 0].clamp_min(0).mean(),
                               (-change[:, 1]).clamp_min(0).mean()))
        return torch.cat((*measurements, geometry))


class DepthEdgeView(BoundaryView):
    def __init__(self, name, yx, depth, view, k):
        self.name = name
        self.pixels = torch.as_tensor(yx, device='cuda')
        self.depth = torch.as_tensor(depth, device='cuda')
        self.view = view
        self.k = k

    def render(self, p, semantic, check=False):
        return self.composite(p, semantic[:, :1], check)[1]


def depth_edge_views(data, root, views, k, names, donors):
    """Select depth jumps touched by a candidate, using the same rays for each method."""
    poses = paired_cameras(data, names, views, k)
    raw = load_scans(data, root/'FAST-LIVO2/runs', set(names))
    intr = k[0].cpu().numpy()
    tree = cKDTree(donors)
    output = []
    for n in names:
        fast, lm = poses[n]
        z = samples(raw[n], fast, intr, (WIDTH, HEIGHT))
        y, x = np.where(np.isfinite(z))
        d = z[y,x]
        local = np.column_stack(((x+.5-intr[0,2])*d/intr[0,0], (y+.5-intr[1,2])*d/intr[1,1], d))
        world = local @ lm[:3,:3].T + lm[:3,3]
        near = tree.query(world)[0] < .18
        pairs = cKDTree(np.column_stack((y,x))).query_pairs(7, output_type='ndarray')
        u, v = pairs.T
        edge = np.abs(d[u]-d[v]) > .28 + .04*np.minimum(d[u], d[v])
        rays = np.unique(pairs[edge & (near[u] | near[v])])
        if len(rays):
            output.append(DepthEdgeView(n, np.column_stack((y[rays],x[rays])), d[rays], views[n], k))
    return output


def edge_changes(cams, base, p, s):
    changes = {}
    for cam, old in zip(cams, base, strict=True):
        hit = cam.render(p, s)
        delta = hit-old
        changes[cam.name] = dict(rays=len(hit), added_front=float(delta[:,0].clamp_min(0).mean()),
                                 lost_hit=float((-delta[:,1]).clamp_min(0).mean()),
                                 in_band=float(hit[:,1].mean()))
    return changes


def boundary_stats(cameras, old, p, s):
    return torch.stack([cam.deltas(cam.render(p, s), original)
                        for cam, original in zip(cameras, old, strict=True)])


def audit(replacements, fit, test, out):
    start = clock()
    rows = []
    for role, cameras in (('train', fit), ('holdout', test)):
        original = [cam.render(replacements.original, replacements.colors, check=True) for cam in cameras]
        for group in replacements.ids:
            p, s = replacements.make([group])
            values = boundary_stats(cameras, original, p, s).cpu().numpy()
            for frame, row in zip(cameras, values, strict=True):
                rows.append(dict(role=role, group=group, mixed=bool(replacements.cross[group]),
                                 members=len(replacements.groups[group]), frame=frame.name,
                                 own_loss_1=float(row[0]), new_spill_1=float(row[1]),
                                 own_loss_2=float(row[2]), new_spill_2=float(row[3]),
                                 new_front=float(row[4]), hit_loss=float(row[5])))
    with (out/'edits.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    profiles = {}
    for role in ('train', 'holdout'):
        for mixed in (False, True):
            groups = {}
            for row in rows:
                if row['role'] != role or row['mixed'] != mixed:
                    continue
                g = row['group']
                y = max(row['new_spill_1'], row['new_spill_2'])
                groups[g] = max(groups.get(g, 0.), y)
            profiles[f'{role}_mixed_{mixed}'] = dict(count=len(groups),
                exceeding=sum(x > SPILL_TOL for x in groups.values()),
                max_spill=max(groups.values(), default=0.))
    return dict(rows=len(rows), scopes=profiles, audit_s=clock()-start)


def audit_depth(edits, train, test, out):
    rows = []
    for role, cameras in (('train', train), ('holdout', test)):
        baseline = [cam.render(edits.original, edits.colors, check=True) for cam in cameras]
        for j in edits.ids:
            p, s = edits.make([j])
            for name, values in edge_changes(cameras, baseline, p, s).items():
                rows.append(dict(role=role, group=j, mixed=bool(edits.cross[j]),
                                 frame=name, **values))
    with (out/'depth-edits.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(rows=len(rows), train_rays={c.name:len(c.depth) for c in train},
                test_rays={c.name:len(c.depth) for c in test})


def photo_and_depth(data, root, poses, k, names, box):
    paired = paired_cameras(data, names, poses, k)
    raw = load_scans(data, root/'FAST-LIVO2/runs', set(names))
    intr = k[0].cpu().numpy()
    frames = []
    for n in names:
        cloud = raw[n]
        inside = in_box(lm_points(cloud, *paired[n]), *box)
        depth = samples(cloud[inside], paired[n][0], intr, (WIDTH, HEIGHT))
        frames.append(Frame(image(data, n), poses[n], k, depth))
    return frames


def training_boundaries(root, data, views, k, train):
    source = root/'FlashSplat/parking_dev_reference.json'
    polygons = json.loads(source.read_text())
    names = sorted(polygons)
    assert set(names).issubset(train)
    poses = paired_cameras(data, names, views, k)
    raw = load_scans(data, root/'FAST-LIVO2/runs', set(names))
    return [BoundaryView(n, masks_from_polygons(polygons[n]),
            samples(raw[n], poses[n][0], k[0].cpu().numpy(), (WIDTH, HEIGHT)), views[n], k)
            for n in names]


class Replay:
    def __init__(self, edits, frames, boundary, base_fit, base_boundary, depth_edges, mode, cap):
        self.edits, self.frames, self.boundary = edits, frames, boundary
        self.base_fit, self.base_boundary = base_fit, base_boundary
        self.depth_edges = depth_edges
        self.mode, self.cap = mode, cap
        self.selected = []
        self.fit_checks = self.boundary_checks = self.depth_checks = 0
        self.rejected_fit = self.rejected_spill = self.rejected_hit = 0

    def verify(self, block):
        p, s = self.edits.make(self.selected+block)
        delta = score_fit(self.frames, p, False)-self.base_fit
        errors = torch.stack((delta[:, 0].amax(), delta[:, 1:-1].amax(), delta[:, -1].amax()))
        self.fit_checks += 1
        if bool((errors > errors.new_tensor(FIT_TOL)).any()):
            self.rejected_fit += 1
            return False
        if self.mode in ('spill', 'joint'):
            result = boundary_stats(self.boundary, self.base_boundary, p, s)
            self.boundary_checks += 1
            if float(result[:, :4].max()) > SPILL_TOL:
                self.rejected_spill += 1
                return False
            if self.mode == 'joint' and float(result[:, 4:].max()) > HIT_TOL:
                self.rejected_hit += 1
                return False
            if self.mode == 'joint' and self.depth_edges[0]:
                self.depth_checks += 1
                changes = edge_changes(*self.depth_edges, p, s)
                if any(max(x['added_front'], x['lost_hit']) > HIT_TOL for x in changes.values()):
                    self.rejected_hit += 1
                    return False
        return True

    def visit(self, block):
        if not block or self.fit_checks >= self.cap:
            return
        if self.verify(block):
            self.selected.extend(block)
        elif len(block) > 1:
            m = len(block)//2
            self.visit(block[:m])
            self.visit(block[m:])


def fit(mode, edits, frames, boundary, bases, depth_edges, cap, out):
    begin = clock()
    engine = Replay(edits, frames, boundary, *bases, depth_edges, mode, cap)
    candidates = [j for j in edits.ids if mode != 'labels' or not edits.cross[j]]
    engine.visit(candidates)
    p, s = edits.make(engine.selected)
    packed = clock()
    as_ply(out/f'{mode}.ply', p)
    result = dict(selected=engine.selected, kept=len(p), removed=len(edits.original)-len(p),
                  groups=len(engine.selected), mixed=int(edits.cross[engine.selected].sum()),
                  fit_checks=engine.fit_checks, boundary_checks=engine.boundary_checks,
                  fit_renders=engine.fit_checks*len(frames), boundary_renders=engine.boundary_checks*len(boundary),
                  depth_renders=engine.depth_checks*len(depth_edges[0]),
                  rejected_fit=engine.rejected_fit, rejected_spill=engine.rejected_spill,
                  rejected_hit=engine.rejected_hit, hit_cap=engine.fit_checks >= cap,
                  check_s=packed-begin, train_s=clock()-begin)
    print(mode, result, flush=True)
    return (p, s), result


def aggregate_boundary(cams, base, p, s):
    values = [cam.render(p, s) for cam in cams]
    by_frame = {}
    for cam, rendered, prev in zip(cams, values, base, strict=True):
        d = cam.deltas(rendered, prev).cpu().tolist()
        same = rendered[1][cam.same]
        by_frame[cam.name] = dict(
            loss_1=d[0], spill_1=d[1], loss_2=d[2], spill_2=d[3], front=d[4], interval_loss=d[5],
            wrong_mass=[float(side[:,1].mean()) if len(side) else None for side in rendered[0]],
            in_band=float(rendered[1][:,1].mean()), same_instance_in_band=float(same[:,1].mean()) if len(same) else None)
    return by_frame


@torch.no_grad()
def main(out, ref, audit_only, cap, edge_depth):
    torch.set_num_threads(2)
    root = Path.home()/'remotecode-bit'
    out.mkdir(parents=True)
    start = clock()
    p, s, views, k, train, tests, data, info, groups, replacement, colors, cross = original_data(root, ref)
    edits = ReplacementSet(p, s, groups, replacement, colors, cross)
    fit_boundary = training_boundaries(root, data, views, k, train)
    donor_xyz = p[np.concatenate(groups), :3].cpu().numpy()
    edge_names = [n for n in tests if 371 <= int(Path(n).stem) <= 515]
    fit_support = {c.name:c.support for c in fit_boundary}
    common = dict(mixed=int(cross.sum()), pool=len(groups), spill_tol=SPILL_TOL, hit_tol=HIT_TOL,
                  training_boundary=fit_support)
    if audit_only:
        evidence, _, _ = heldout_geometry(data, views, k, tests, info['box'], root/'FlashSplat/runs/E052')
        test_boundary = [BoundaryView(n, r, z, views[n], k) for n,(r,z,_,_) in evidence.items()]
        result = audit(edits, fit_boundary, test_boundary, out)
        summary = dict(**common, **result, test_support={c.name:c.support for c in test_boundary},
                       wall_s=clock()-start)
        if edge_depth:
            train_edge = depth_edge_views(data, root, views, k, FIT, donor_xyz)
            test_edge = depth_edge_views(data, root, views, k, edge_names, donor_xyz)
            summary['depth_audit'] = audit_depth(edits, train_edge, test_edge, out)
            summary['wall_s'] = clock()-start
        (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
        print(summary, flush=True)
        return

    frames = photo_and_depth(data, root, views, k, FIT, info['box'])
    fit_base = score_fit(frames, p, False)
    boundary_base = [cam.render(p, s, check=True) for cam in fit_boundary]
    train_edge = depth_edge_views(data, root, views, k, FIT, donor_xyz) if edge_depth else []
    train_depth = train_edge, [cam.render(p, s, check=True) for cam in train_edge]
    setup = clock()-start
    variants, stats = {'original':(p,s)}, {'original':dict(kept=len(p), train_s=0, removed=0)}
    for mode in REPLAY_ORDER:
        variants[mode], stats[mode] = fit(mode, edits, frames, fit_boundary, (fit_base, boundary_base),
                                          train_depth, cap, out)
    assert stats['geometry']['selected'] == edits.ids
    setup_test = clock()
    evidence, planes, scans = heldout_geometry(data, views, k, tests, info['box'], root/'FlashSplat/runs/E052')
    test_boundary = [BoundaryView(n, r, z, views[n], k) for n,(r,z,_,_) in evidence.items()]
    test_base = [cam.render(p, s, check=True) for cam in test_boundary]
    test_edge = depth_edge_views(data, root, views, k, edge_names, donor_xyz) if edge_depth else []
    test_depth = test_edge, [cam.render(p, s, check=True) for cam in test_edge]
    lp = LPIPS().cuda().eval()
    setup_test = clock()-setup_test
    for mode, (map_p, map_s) in variants.items():
        t = clock()
        record, _ = evaluate(map_p, map_s, views, k, tests, data, lp, evidence, planes, out, mode)
        record['holdout_boundary'] = aggregate_boundary(test_boundary, test_base, map_p, map_s)
        record['holdout_depth_edges'] = edge_changes(*test_depth, map_p, map_s)
        record['test_s'] = clock()-t
        stats[mode].update(record)
        stats[mode]['total_s'] = setup + stats[mode]['train_s'] + setup_test + record['test_s']
        print('test', mode, stats[mode]['PSNR'], stats[mode]['f1_3px'], flush=True)
    print('done', clock()-start, flush=True)
    result = dict(**common, fit_frames=list(FIT), test_frames=len(tests), plane_scans=scans,
                  test_support={c.name:c.support for c in test_boundary},
                  depth_edge_train={c.name:len(c.depth) for c in train_edge},
                  depth_edge_test={c.name:len(c.depth) for c in test_edge},
                  setup_s=setup, test_setup_s=setup_test, wall_s=clock()-start, results=stats)
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exp')
    parser.add_argument('--ref', type=Path, default=Path('runs/E201'))
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--edge-depth', action='store_true')
    parser.add_argument('--cap', type=int, default=128)
    args = parser.parse_args()
    main(Path('runs')/args.exp, args.ref, args.audit_only, args.cap, args.edge_depth)
