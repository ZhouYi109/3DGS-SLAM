"""Compare instance-guarded and geometry-only sheet replacements on FastGS E038."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch.nn.functional as F
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics

from bench import clock, load_scans, read_fast_cameras, samples
from exposure_test import read
from region_trial import FIT_TOL, State, score_fit
from surface_region import footprint, plane_probes, sheet_forest, voxel_means


WIDTH, HEIGHT = 640, 400
FIT = tuple(f'{n:06}.png' for n in range(401, 490, 8))
PROBE = tuple(f'{n:06}.png' for n in range(435, 476, 8))
TARGETS = (257, 258)
CUT = np.array([.48, .44])


def pack(scene):
    return torch.cat([scene['means'], scene['quats'], scene['scales'],
                      scene['opacities'][:, None], scene['colors'].flatten(1)], dim=1)


def image(data, name):
    with Image.open(data/'images'/name) as src:
        return torch.as_tensor(np.array(src.convert('RGB')), device='cuda')


def render(p, view, k, semantic=None):
    options = dict(means=p[:, :3].contiguous(), quats=p[:, 3:7].contiguous(),
                   scales=p[:, 7:10].contiguous(), opacities=p[:, 10].contiguous(),
                   viewmats=view, Ks=k, width=WIDTH, height=HEIGHT, eps2d=.3, packed=True)
    if semantic is not None:
        return rasterization(colors=semantic, **options)[0][0]
    rgbd, alpha, _ = rasterization(colors=p[:, 11:].view(-1, 16, 3).contiguous(),
                                   sh_degree=3, render_mode='RGB+ED', **options)
    return rgbd[0, ..., :3].clamp(0, 1), rgbd[0, ..., 3], alpha[0, ..., 0]


def in_box(points, lo, hi):
    return ((points >= lo) & (points <= hi)).all(axis=1)


def paired_cameras(data, names, views, k):
    fast, intrinsic = read_fast_cameras(data, names)
    np.testing.assert_allclose(intrinsic, k[0].cpu().numpy())
    lm = np.linalg.inv(np.concatenate([views[n].cpu().numpy() for n in names], axis=0))
    return dict(zip(names, zip(fast, lm, strict=True), strict=True))


def lm_points(points, fast, lm):
    local = (points - fast[:3, 3]) @ fast[:3, :3]
    return local @ lm[:3, :3].T + lm[:3, 3]


def calibration_spread(cameras):
    fast, lm = [np.stack(items) for items in zip(*cameras.values())]
    rotations = lm[:, :3, :3] @ fast[:, :3, :3].transpose(0, 2, 1)
    avg = Rotation.from_matrix(rotations).mean().as_matrix()
    moved = fast[:, :3, 3] @ avg.T
    delta = lm[:, :3, 3] - moved
    residual = delta - delta.mean(0)
    return dict(center_rms_m=float(np.square(residual).sum(1).mean()**.5),
                rotation_p90_deg=float(np.quantile(Rotation.from_matrix(rotations @ avg.T).magnitude(), .9)*180/np.pi))


class Frame:
    def __init__(self, target, view, k, depth):
        self.target = target.float() / 255
        self.view = view
        self.k = k
        self.depth = torch.as_tensor(depth, device='cuda')
        self.valid = self.depth.isfinite()

    def render(self, scene, *, isolated=False):
        return render(scene, self.view, self.k)

    def loss(self, result, *, focus=False):
        rgb, z, a = result
        residual = (rgb - self.target).abs().mean(-1)
        tiles = F.avg_pool2d(residual[None, None], 32, stride=32).flatten()
        mask = self.valid
        depth = z[mask] / self.depth[mask] - 1
        depth = (depth.abs().mul(10).clamp_max(1)*a[mask] + 1-a[mask]).mean()
        return torch.cat((residual.mean()[None], tiles, depth[None]))


class RecordedState(State):
    def __init__(self, p, frames, cap, base):
        super().__init__(p, frames, cap, base, False)
        self.used = []

    def verify(self, edits):
        if super().verify(edits):
            self.used.extend(edits)
            return True
        return False


def ids_in(edit, labels):
    ids = labels[edit.rows]
    return np.unique(ids[ids > 1])


def guard(forest, labels):
    blocked = 0

    def visit(edit):
        nonlocal blocked
        children = tuple(child for e in edit.children for child in visit(e))
        if len(ids_in(edit, labels)) > 1:
            blocked += 1
            return children
        return (replace(edit, children=children),)

    return [node for root in forest for node in visit(root)], blocked


def as_ply(path, scene):
    p = scene.cpu().numpy()
    sh = p[:, 11:].reshape(len(p), 16, 3)
    fields = ['x', 'y', 'z', 'nx', 'ny', 'nz'] + [f'f_dc_{i}' for i in range(3)]
    fields += [f'f_rest_{i}' for i in range(45)] + ['opacity']
    fields += [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)]
    a = np.empty(len(p), dtype=[(name, '<f4') for name in fields])
    opacity = np.clip(p[:, 10:11], 1e-6, 1-1e-6)
    values = np.column_stack((p[:, :3], np.zeros_like(p[:, :3]), sh[:, 0],
                              sh[:, 1:].transpose(0, 2, 1).reshape(len(p), 45),
                              np.log(opacity/(1-opacity)), np.log(p[:, 7:10]), p[:, 3:7]))
    for i, name in enumerate(fields):
        a[name] = values[:, i]
    PlyData([PlyElement.describe(a, 'vertex')], text=False).write(str(path))


def method(tag, original, frames, forest, base, data, folder, cap):
    begin = clock()
    p, trusted, semantic = data
    candidates, blocked = guard(forest, trusted) if tag == 'guarded' else (forest, 0)
    state = RecordedState(original, frames, cap, base)
    state.visit(candidates)
    new = state.region()
    keep = state.primary.cpu().numpy()
    assert len(new) + state.removed == len(original)
    groups = [e.rows for e in state.used]
    mix = [ids_in(e, trusted) for e in state.used]
    cross = np.array([len(x) > 1 for x in mix], dtype=bool)
    involving_cars = np.array([np.isin(x, TARGETS).any() for x in mix], dtype=bool)
    assert tag != 'guarded' or not cross.any()
    if groups:
        weight = p[:, 10] * np.prod(np.sort(p[:, 7:10], axis=1)[:, 1:], axis=1)
        merged = np.stack([np.average(semantic[g], axis=0, weights=weight[g]) for g in groups])
        soft = np.concatenate((semantic[keep], merged))
        consumed = np.concatenate(groups)
        assert len(consumed) == len(np.unique(consumed))
    else:
        soft = semantic[keep]
    scored = clock()
    as_ply(folder/f'{tag}.ply', new)
    np.savez_compressed(folder/f'{tag}-provenance.npz', kept=np.flatnonzero(keep),
                        source=np.concatenate(groups) if groups else np.array([], dtype=np.int64),
                        boundaries=np.cumsum([len(g) for g in groups]), semantic=soft,
                        cross=cross)
    end = clock()
    result = dict(kept=len(new), removed=state.removed, accepted=state.accepted,
                  root_proposals=len(candidates), blocked_nodes=blocked,
                  mixed_groups=int(cross.sum()), mixed_with_target=int((cross & involving_cars).sum()),
                  both_target_ids=sum(bool(np.isin(TARGETS, x).all()) for x in mix),
                  fit_renders=state.renders, checks=state.checked, hit_cap=state.checked >= cap,
                  elapsed_s=end-begin, serialize_s=end-scored, verify_s=state.render_s)
    return new, torch.as_tensor(soft, dtype=torch.float32, device='cuda'), result


def heldout_geometry(data, views, k, tests, box, test_dir):
    # Nearby independent scans increase the density for estimating world-space normals.
    names = [n for n in tests if 323 <= int(Path(n).stem) <= 563]
    assert set(PROBE).issubset(names)
    cameras = paired_cameras(data, names, views, k)
    scans = load_scans(data, Path('../FAST-LIVO2/runs'), set(names))
    fx, fy, cx, cy = k[0, 0, 0].item(), k[0, 1, 1].item(), k[0, 0, 2].item(), k[0, 1, 2].item()
    frames, object_points = {}, [[], []]
    for name in PROBE:
        with Image.open(test_dir/f'reference_id_{name}') as src:
            ref = np.array(src)
        fast, lm = cameras[name]
        z = samples(scans[name], fast, k[0].cpu().numpy(), (WIDTH, HEIGHT))
        side = [ref == i for i in (1, 2)]
        near = [distance_transform_edt(~s) <= 12 for s in side]
        coords = [np.argwhere(m & n & np.isfinite(z)) for m, n in zip(side, near[::-1])]
        if all(len(x) for x in coords):
            distance, ids = cKDTree(coords[1]).query(coords[0])
            first = coords[0][distance <= 24]
            second = coords[1][ids[distance <= 24]]
            paired = np.stack((first, second), 1)
        else:
            paired = np.empty((0, 2, 2), dtype=np.int64)
        for j, mask in enumerate(side):
            y, x = np.where(binary_erosion(mask, iterations=3) & np.isfinite(z))
            d = z[y, x]
            local = np.stack(((x+.5-cx)*d/fx, (y+.5-cy)*d/fy, d), axis=1)
            object_points[j].append(local @ lm[:3, :3].T + lm[:3, 3])
        frames[name] = ref, z, paired, near
    clouds = [lm_points(scans[n], *cameras[n]) for n in names]
    support = voxel_means(np.concatenate([p[in_box(p, *box)] for p in clouds]), .025)
    points, normals, _ = plane_probes(support)
    index = cKDTree(points)
    side_ids = []
    for pts in object_points:
        distance, match = index.query(np.concatenate(pts))
        side_ids.append(np.unique(match[distance <= .045]))
    # Require an unambiguous side attachment from the manual-mask returns.
    planes = []
    for j, ids in enumerate(side_ids):
        own = np.setdiff1d(ids, side_ids[1-j], assume_unique=True)
        planes.append((points[own], normals[own]))
    return frames, planes, len(names)


def boundary(pred, truth):
    b1, b2 = [m & ~binary_erosion(m) for m in (pred, truth)]
    precision = (b1 & (distance_transform_edt(~b2) <= 3)).sum() / max(1, int(b1.sum()))
    recall = (b2 & (distance_transform_edt(~b1) <= 3)).sum() / max(1, int(b2.sum()))
    return 2*precision*recall/max(1e-8, precision+recall)


def evaluate(p, semantic, views, k, tests, data, lp, evidence, planes, folder, tag):
    start = clock()
    metric = ImageMetrics(lp)
    boundary_metric, depth_metric, views_store = [], [], {}
    for name in tests:
        rgb, depth, a = render(p, views[name], k)
        gt = image(data, name)
        byte = rgb.mul(255).round().byte()
        metric.add([(byte.permute(2, 0, 1), gt.permute(2, 0, 1))])
        if name not in evidence:
            continue
        reference, lidar, paired, near = evidence[name]
        mass = render(p, views[name], k, semantic).cpu().numpy()
        decision = mass.argmax(2)
        strength = mass.max(2)
        pred = np.where(strength >= CUT[decision], decision+1, 0)
        for side in (1, 2):
            true, found = reference == side, pred == side
            band = near[2-side] & true
            boundary_metric.append(dict(frame=name, side=side,
                iou=float((true & found).sum() / (true | found).sum()),
                f1=float(boundary(found, true)),
                wrong=int(((pred == 3-side) & band).sum()), band=int(band.sum())))
        valid = np.isfinite(lidar)
        depth_error = np.abs(depth.cpu().numpy()/lidar-1)
        good = valid & (a.cpu().numpy() >= .85) & (depth_error < .05)
        if len(paired):
            y, x = paired.transpose((2, 0, 1))
            depth_metric.append(good[y, x])
        views_store[name] = byte.cpu().numpy(), pred.astype(np.uint8), gt.cpu().numpy()
    per_view = {key: values.tolist() for key, values in metric.per_view_scores().items()}
    with (folder/f'{tag}-rgb.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', *per_view])
        writer.writerows([name, *[xs[i] for xs in per_view.values()]] for i, name in enumerate(tests))
    with (folder/f'{tag}-boundary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(boundary_metric[0]))
        writer.writeheader()
        writer.writerows(boundary_metric)
    pair = np.concatenate(depth_metric) if depth_metric else np.empty((0, 2), dtype=bool)
    geometry = []
    p_cpu = p.cpu().numpy()
    for pts, normals in planes:
        if len(pts):
            covered, extent = footprint(p_cpu, pts, normals)
            geometry.append(dict(probes=len(pts), cover25=float(covered.mean()),
                                 extent_mm=float(np.median(extent)*1000)))
        else:
            geometry.append(dict(probes=0, cover25=None, extent_mm=None))
    result = {key: float(np.mean(xs)) for key,xs in per_view.items()}
    result.update(f1_3px=float(np.mean([m['f1'] for m in boundary_metric])),
                  mask_miou=float(np.mean([m['iou'] for m in boundary_metric])),
                  cross_pixels=sum(m['wrong'] for m in boundary_metric),
                  cross_band_pixels=sum(m['band'] for m in boundary_metric),
                  lidar_pairs=len(pair),
                  lidar_pairs_both5=float(pair.all(1).mean()) if len(pair) else None,
                  lidar_pairs_sides5=pair.mean(0).tolist() if len(pair) else None,
                  plane_by_side=geometry, test_s=clock()-start)
    return result, views_store


def gallery(folder, all_images):
    scale = 320, 200
    canvas = Image.new('RGB', (scale[0]*6, (scale[1]+18)*len(PROBE)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    tint = np.array([[0,0,0], [45,215,185], [255,154,51]], dtype=np.uint8)
    for i, name in enumerate(PROBE):
        rgb, _, gt = all_images['original'][name]
        columns = [('GT', gt), ('Original', rgb)]
        for tag in ('geometry', 'guarded'):
            rgb, ids, _ = all_images[tag][name]
            overlay = rgb.copy()
            mask = ids > 0
            overlay[mask] = .52*rgb[mask]+.48*tint[ids[mask]]
            label = tag.title()
            columns.extend(((label, rgb), (f'{label} instances', overlay)))
        y = i*(scale[1]+18)
        for j, (label, im) in enumerate(columns):
            canvas.paste(Image.fromarray(im).resize(scale, Image.Resampling.LANCZOS), (j*scale[0], y))
            draw.text((j*scale[0]+4, y+scale[1]+1), f'{name} {label}', fill='white')
    canvas.save(folder/'comparison.jpg', quality=92)


@torch.no_grad()
def main(root, folder, cap, prepare_only):
    torch.set_num_threads(2)
    start = clock()
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    scene, labels, views, k, train, test, data = read(root)
    assert set(FIT).issubset(train) and set(PROBE).issubset(test)
    labels = labels.cpu().numpy()
    e052, e053 = [root/f'FlashSplat/runs/{i}' for i in ('E052','E053')]
    cars = np.load(e052/'labels.npy')
    assert np.array_equal(labels[cars>0], cars[cars>0]+256)
    original = pack(scene)
    expected = original.cpu().numpy()
    confidence = np.load(e053/'instance_opacity.npy') / np.maximum(expected[:, 10], 1e-5)
    trusted = np.where(confidence >= .55, labels, 0)
    semantic = np.load(e052/'instance_opacity.npy') / np.maximum(expected[:, 10:11], 1e-5)
    assert semantic.shape == (len(original), 2)
    xyz = expected[:, :3]
    a, b = np.stack([np.quantile(xyz[labels == i], [.10, .90], axis=0) for i in TARGETS]).transpose(1, 0, 2)
    lo, hi = a.min(0)-.50, b.max(0)+.50
    training_scans = [name for name in train if 365 <= int(Path(name).stem) <= 513][::3]
    training_names = sorted(set(training_scans) | set(FIT))
    cams = paired_cameras(data, training_names, views, k)
    raw = load_scans(data, root/'FAST-LIVO2/runs', set(training_names))
    in_region = {}
    for name, cloud in raw.items():
        lm = lm_points(cloud, *cams[name])
        in_region[name] = in_box(lm, lo, hi)
    witness = voxel_means(np.concatenate([lm_points(raw[n][in_region[n]], *cams[n])
                                          for n in training_names]), .024)
    distance, indices = cKDTree(witness).query(xyz)
    eligible = np.flatnonzero(in_box(xyz, lo, hi) & (distance <= .14) & (expected[:, 10] >= 1/255))
    forest = sheet_forest(expected, eligible, witness, indices)
    summary = dict(world_rows=len(original), box=[lo.tolist(), hi.tolist()], eligible=len(eligible),
                   confident_targets={str(i): int((trusted[eligible]==i).sum()) for i in TARGETS},
                   train=list(FIT), scans=len(training_names), witness=len(witness),
                   geom_roots=len(forest), geom_cross_roots=sum(len(ids_in(e, trusted))>1 for e in forest),
                   target_mixed_roots=sum(bool(np.isin(ids_in(e, trusted), TARGETS).any()) and
                                          len(ids_in(e, trusted))>1 for e in forest),
                   both_targets_in_root=sum(bool(np.isin(TARGETS, ids_in(e, trusted)).all()) for e in forest),
                   registration=calibration_spread(cams), tolerances=list(FIT_TOL), cap=cap)
    print(summary, flush=True)
    if prepare_only:
        summary['wall_s'] = clock()-start
        (folder/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
        return
    frames = [Frame(image(data, n), views[n], k,
                    samples(raw[n][in_region[n]], cams[n][0], k[0].cpu().numpy(), (WIDTH, HEIGHT)))
              for n in FIT]
    assert all(int(f.valid.sum()) >= 20 for f in frames)
    base = score_fit(frames, original, False)
    setup = clock()-start
    stats, fitted = {}, {}
    for tag in ('geometry', 'guarded'):
        p, s, record = method(tag, original, frames, forest, base,
                              (expected, trusted, semantic), folder, cap)
        fitted[tag] = p, s
        stats[tag] = record
        print(tag, record, flush=True)
    build_end = clock()
    evidence, planes, plane_scans = heldout_geometry(data, views, k, test, (lo, hi), e052)
    lp = LPIPS().cuda().eval()
    test_setup = clock()-build_end
    maps = dict(original=(original, torch.as_tensor(semantic, device='cuda')), **fitted)
    stats['original'] = dict(kept=len(original), elapsed_s=0, removed=0)
    pics = {}
    for tag, (p, s) in maps.items():
        result, pics[tag] = evaluate(p, s, views, k, test, data, lp, evidence, planes, folder, tag)
        stats[tag].update(result)
        stats[tag]['total_s'] = setup + stats[tag]['elapsed_s'] + test_setup + result['test_s']
        print('eval', tag, stats[tag], flush=True)
    gallery(folder, pics)
    summary.update(tests=len(test), boundary_test=list(PROBE), plane_scans=plane_scans,
                   prepare_s=setup, test_setup_s=test_setup,
                   wall_s=clock()-start, results=stats)
    (folder/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exp')
    parser.add_argument('--cap', type=int, default=512)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    main(Path.home()/'remotecode-bit', Path('runs')/args.exp, args.cap, args.prepare_only)
