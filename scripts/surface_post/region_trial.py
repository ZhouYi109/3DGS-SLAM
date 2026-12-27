"""Bounded, multi-view comparison of pair merging and supported-sheet replacement."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from PIL import Image
from scipy.spatial import cKDTree
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics

from bench import DATA, RUN, WH, clock, load_scans, read
from edit_trial import rgba_inputs
from edge_audit import jumps
from project import load_rgb
from surface_region import footprint, pairs, plane_probes, sheet_forest, voxel_means
from trial import take


ANCHOR = '000387.png'
ANCHOR_PIXEL = (104, 138)
RADIUS = 1.40
WIDTH, HEIGHT = 168, 144
FIT_TOL = (.001, .006, .012)
SCAN_ROOT = Path('../FAST-LIVO2/runs')
BASE_FRAMES = (371, 375, 379, 383, 387, 391, 395)
CHECK_FRAMES = (370, 372, 374, 376, 378, 382, 386, 390, 392, 394)
PROBE_FRAMES = (335, 520)


def project(xyz, v, k):
    camera = xyz @ v[:3, :3].T + v[:3, 3]
    uv = camera[..., :2] / camera[..., 2:3] * k.diag()[:2] + k[:2, 2]
    return uv


def inside(points, center, radius):
    return ((points - center) ** 2).sum(1) <= radius**2


def rectangular_frustum(p, xyz, radii, v, k, edited):
    fx, fy = k.diag()[:2]
    cx, cy = k[:2, 2]
    z = torch.zeros_like(cx)
    directions = torch.stack((fx, z, cx + 6, -fx, z, WIDTH - cx + 6,
                              z, fy, cy + 6, z, -fy, HEIGHT - cy + 6)).reshape(4, 3)
    planes = F.normalize(directions, dim=1)
    x = (planes @ v[:3, :3]).T
    b = planes @ v[:3, 3]
    valid = ((xyz @ x + b >= -radii[:, None]).all(1)) & ~edited
    return p[valid]


class Camera:
    def __init__(self, name, view, intrinsic, center, photo, depth, near):
        self.name = name
        self.view = view
        self.near = float(near)
        uv = project(center, view, intrinsic).round().long().tolist()
        self.left = min(max(0, uv[0] - WIDTH // 2), WH[0] - WIDTH)
        self.top = min(max(0, uv[1] - HEIGHT // 2), WH[1] - HEIGHT)
        area = (slice(self.top, self.top + HEIGHT), slice(self.left, self.left + WIDTH))
        self.k = intrinsic.clone()
        self.k[:2, 2] -= self.k.new_tensor([self.left, self.top])
        self.photo = photo[area].float()
        self.depth = depth[area].float()
        self.valid = self.depth.isfinite()
        y, x = torch.where(self.valid)
        z = self.depth[self.valid]
        pixels = torch.stack((x + .5, y + .5), 1)
        rays = (pixels - self.k[:2, 2]) / self.k.diag()[:2]
        camera_xyz = torch.cat((rays * z[:, None], z[:, None]), dim=1)
        world_xyz = (camera_xyz - view[:3, 3]) @ view[:3, :3]
        self.valid[self.valid.clone()] = inside(world_xyz, center, RADIUS)
        self.samples = int(self.valid.sum())

    def prepare(self, p, xyz, radii, edited):
        self.context = rectangular_frustum(p, xyz, radii, self.view, self.k, edited)

    def render(self, region, *, diagnostic=False, isolated=False):
        p = region if isolated else torch.cat((self.context, region))
        inputs = rgba_inputs(p)
        if diagnostic:
            # Rasterize a binary attribute to recover the actual composited weight of the edit region.
            labels = torch.zeros_like(p[:, 10:11])
            labels[-len(region):] = 1
            inputs['colors'] = torch.cat((inputs['colors'], labels), dim=1)
        rgbd, alpha, _ = rasterization(**inputs, viewmats=self.view[None],
            Ks=self.k[None], width=WIDTH, height=HEIGHT, near_plane=self.near,
            eps2d=.01, packed=True, render_mode='RGB+ED')
        render = rgbd[0, ..., :3].clamp(0, 1), rgbd[0, ..., -1], alpha[0, ..., 0]
        return (*render, rgbd[0, ..., 3]) if diagnostic else render

    def loss(self, render, *, focus=False):
        rgb, z, a = render
        residual = (rgb - self.photo).abs().mean(dim=-1)
        if focus:
            # Only score rays with training surface evidence inside the isolated region.
            weight = F.avg_pool2d(self.valid[None, None].float(), 24, stride=24).flatten()
            candidate = F.avg_pool2d((residual*self.valid)[None, None], 24, stride=24).flatten()
            blocks = torch.where(weight >= 8 / 576, candidate / weight.clamp_min(1e-6), 0.)
            color = residual[self.valid].mean()
        else:
            blocks = F.avg_pool2d(residual[None, None], 24, stride=24).flatten()
            color = residual.mean()
        error = (z[self.valid] / self.depth[self.valid] - 1).abs()
        depth = (error.div(.10).clamp_max(1) * a[self.valid] + 1 - a[self.valid]).mean()
        return torch.cat((color[None], blocks, depth[None]))


def inputs():
    data = take(Path('runs/E087/rays.pt'))
    lidar = torch.load('runs/E136/hits.pt', weights_only=True)
    names = data['names']
    assert names == lidar['names']
    train_idx = [names.index(f'{i:06}.png') for i in BASE_FRAMES]
    i = names.index(ANCHOR)
    view, k = data['views'][i], data['k']
    x,y = ANCHOR_PIXEL
    depth = lidar['depth'][i, y-4:y+5, x-4:x+5]
    z = depth[depth.isfinite()].median().item()
    cam = k.new_tensor([x + .5, y + .5, 1])
    center = (torch.linalg.solve(k, cam)*z - view[:3, 3]) @ view[:3, :3]
    fit = [Camera(names[i], data['views'][i], k, center, data['photo'][i],
                  lidar['depth'][i].cuda(), data['near'][i]) for i in train_idx]
    scans = load_scans(DATA, SCAN_ROOT, {names[i] for i in train_idx})
    c = center.cpu().numpy()
    points = np.concatenate([p[inside(p, c, RADIUS + .18)] for p in scans.values()])
    witness = voxel_means(points, .024)
    assert len(witness) >= 12 and all(cam.samples >= 20 for cam in fit), (
        z, c.tolist(), len(witness), [(cam.name, cam.samples, cam.left, cam.top) for cam in fit])
    return fit, center, k, witness, z


def heldout(center, k):
    _, keys, names, poses, check_k, near = read()
    assert np.allclose(check_k, k.cpu().numpy())
    wanted = [f'{x:06}.png' for x in CHECK_FRAMES]
    check = [names.index(n) for n in wanted]
    assert not set(wanted).intersection(keys)
    lidar = torch.load('runs/E086/lidar.pt', weights_only=True)
    truth = load_rgb(wanted)
    cams = [Camera(names[i], torch.tensor(np.linalg.inv(poses[len(keys)+i]),
                   dtype=torch.float32, device='cuda'), k, center, truth[j],
                   lidar[i].cuda(), near[i]) for j,i in enumerate(check)]
    # Use a wider, frozen test-only scan interval for 3D normals than for RGB crops.
    probe_names = {n for n in names if PROBE_FRAMES[0] <= int(Path(n).stem) <= PROBE_FRAMES[1]}
    assert not probe_names.intersection(keys)
    scans = load_scans(DATA, SCAN_ROOT, probe_names)
    c = center.cpu().numpy()
    p = np.concatenate([xyz[inside(xyz, c, RADIUS - .12)] for xyz in scans.values()])
    probes = plane_probes(voxel_means(p, .025))
    return cams, probes, len(scans)


class State:
    def __init__(self, p, fit, cap, base_loss, isolated):
        self.p = p
        self.fit = fit
        self.cap = cap
        self.primary = torch.ones(len(p), device=p.device, dtype=torch.bool)
        self.replacements = []
        self.base = base_loss
        self.isolated = isolated
        self.checked = self.renders = self.accepted = self.removed = 0
        self.render_s = 0.

    def region(self, active=None, more=None):
        chunks = [self.p[self.primary if active is None else active], *self.replacements]
        if more is not None:
            chunks.append(more)
        return torch.cat(chunks)

    def verify(self, edits):
        flag = self.primary.clone()
        flag[np.concatenate([e.rows for e in edits])] = False
        more = torch.as_tensor(np.stack([e.value for e in edits]), device=self.p.device)
        region = self.region(flag, more)
        start = clock()
        losses = score_fit(self.fit, region, self.isolated)
        self.render_s += clock() - start
        self.checked += 1
        self.renders += len(self.fit)
        delta = losses - self.base
        passes = torch.stack((delta[:, 0].amax(), delta[:, 1:-1].amax(),
                              delta[:, -1].amax()))
        if bool((passes <= passes.new_tensor(FIT_TOL)).all()):
            self.primary = flag
            self.replacements.append(more)
            self.accepted += len(edits)
            self.removed += sum(len(e.rows) - 1 for e in edits)
            return True
        return False

    def visit(self, batch):
        if not len(batch) or self.checked >= self.cap:
            return
        if self.verify(batch):
            return
        if len(batch) == 1:
            self.visit(batch[0].children)
            return
        split = len(batch) // 2
        self.visit(batch[:split])
        self.visit(batch[split:])


def write_map(folder, tag, region, kept):
    torch.save(dict(gaussians=region.cpu(), kept_world_ids=kept.cpu()),
               folder/f'{tag}.pt')


def score_fit(cameras, region, isolated):
    return torch.stack([cam.loss(cam.render(region, isolated=isolated), focus=isolated)
                        for cam in cameras])


def run(method, folder, original, ids, fit, p, eligible, witness, witness_ids, cap, base_loss, isolated):
    start = clock()
    candidates = pairs(p, eligible) if method == 'pair' else sheet_forest(p, eligible, witness, witness_ids)
    proposed = clock()
    state = State(original, fit, cap, base_loss, isolated)
    state.visit(candidates)
    region = state.region()
    assert len(region) == len(original) - state.removed
    write_map(folder, method, region, ids[state.primary])
    stop = clock()
    stats = dict(input_count=len(original), eligible=len(eligible), roots=len(candidates),
                 potential_root_removals=sum(len(e.rows)-1 for e in candidates),
                 kept=len(region), net_removed=state.removed, accepted=state.accepted,
                 batch_checks=state.checked, fit_renders=state.renders, hit_cap=state.checked>=cap,
                 propose_s=proposed-start, train_s=stop-start, verification_s=state.render_s)
    return region, stats


def measure(tag, region, cams, probes, context, lpips, folder):
    start = clock()
    metric = ImageMetrics(lpips)
    pictures = []
    isolated_pictures = []
    depths = []
    isolated = []
    contribution = []
    for cam in cams:
        rgb, z, a, weight = cam.render(region, diagnostic=True)
        gt, image = [(im * 255).round().byte() for im in (cam.photo, rgb)]
        metric.add([(image.permute(2,0,1), gt.permute(2,0,1))])
        depths.append((z, a))
        pictures.append(image.cpu().numpy())
        contribution.append(weight[cam.valid])
        local_rgb, local_z, local_a = cam.render(region, isolated=True)
        isolated.append((local_rgb, local_z, local_a))
        isolated_pictures.append(local_rgb.mul(255).round().byte().cpu().numpy())
    per_view = {key: value.tolist() for key, value in metric.per_view_scores().items()}
    score = {key: float(np.mean(value)) for key, value in per_view.items()}
    with (folder/f'{tag}-per-view.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['name', *per_view])
        for i, cam in enumerate(cams):
            writer.writerow([cam.name, *[values[i] for values in per_view.values()]])
    lidar = torch.stack([cam.depth.masked_fill(~cam.valid, float('inf')) for cam in cams])
    valid = lidar.isfinite()
    z, alpha = [torch.stack(part) for part in zip(*depths)]
    error = (z[valid] / lidar[valid] - 1).abs()
    covered = alpha[valid] >= .85
    score['lidar_alpha85'] = float(covered.float().mean())
    score['lidar_inlier5'] = float((covered & (error < .05)).float().mean())
    score['lidar_returns'] = int(valid.sum())
    weight = torch.cat(contribution)
    score['region_weight_mean'] = float(weight.mean())
    score['region_weight_over_05'] = float((weight >= .05).float().mean())
    rgb_local, z_local, alpha_local = [torch.stack(part) for part in zip(*isolated)]
    err_local = (z_local[valid] / lidar[valid] - 1).abs()
    cover_local = alpha_local[valid] >= .85
    photo = torch.stack([cam.photo for cam in cams])
    score['isolated_return_rgb_l1'] = float((rgb_local[valid] - photo[valid]).abs().mean())
    score['isolated_return_alpha85'] = float(cover_local.float().mean())
    score['isolated_return_inlier5'] = float((cover_local & (err_local < .05)).float().mean())
    full_lidar = torch.stack([cam.depth for cam in cams])
    full_valid = full_lidar.isfinite()
    pairs_2d = jumps(full_lidar.cpu().numpy())
    # The opposite side of a visible depth jump may lie outside the edited sphere.
    pairs_2d = pairs_2d[valid[full_valid].cpu().numpy()[pairs_2d].any(axis=1)]
    good = ((alpha[full_valid] >= .85) & ((z[full_valid] / full_lidar[full_valid] - 1).abs() < .10)).cpu().numpy()
    score['jump_pairs'] = len(pairs_2d)
    score['jump_both10'] = float(good[pairs_2d].all(1).mean()) if len(pairs_2d) else None
    points, normals, folds = probes
    good_plane, extent = footprint(np.concatenate((context, region.cpu().numpy())), points, normals)
    score['plane_probes'] = len(points)
    score['plane_covered25'] = float(good_plane.mean())
    score['plane_extent_mm'] = float(np.median(extent) * 1000)
    score['fold_pairs'] = len(folds)
    score['fold_both25'] = float(good_plane[folds].all(1).mean()) if len(folds) else None
    horizontal = np.abs(normals[:, 2]) >= .85
    angled = folds[horizontal[folds].sum(1) == 1]
    if len(angled):
        h = np.unique(angled[horizontal[angled]])
        s = np.unique(angled[~horizontal[angled]])
        score.update(fold_horizontal_count=len(h), fold_other_count=len(s),
                     fold_horizontal_cover25=float(good_plane[h].mean()),
                     fold_other_cover25=float(good_plane[s].mean()))
    np.savez_compressed(folder/f'{tag}-geometry.npz', points=points, normals=normals,
                        folds=folds, covered=good_plane, extent=extent, depth_pairs=pairs_2d,
                        depth_good=good)
    score['test_s'] = clock() - start
    return score, pictures, isolated_pictures


def comparison(cams, pictures, target):
    from PIL import ImageDraw
    canvas = Image.new('RGB', (4*WIDTH, len(cams)*(HEIGHT+19)), (24,24,24))
    draw = ImageDraw.Draw(canvas)
    for i, cam in enumerate(cams):
        values = (cam.photo.mul(255).round().byte().cpu().numpy(), *[xs[i] for xs in pictures])
        y = (HEIGHT+19)*i
        for j,(label, im) in enumerate(zip(('RGB', 'E069', 'Pair', 'Sheet'), values, strict=True)):
            canvas.paste(Image.fromarray(im), (j*WIDTH,y))
            draw.text((j*WIDTH+3, y+HEIGHT+2),f'{cam.name}  {label}',fill='white')
    canvas.save(target)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('exp')
    parser.add_argument('--max-checks', type=int, default=128)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--isolated-fit', action='store_true')
    args = parser.parse_args()
    folder = Path('runs')/args.exp
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    t = clock()
    fit, center, k, witness, z = inputs()
    world = take(RUN/'E069/world.pt')
    xyz = world[:, :3].contiguous()
    radii = world[:, 7:10].amax(1) * 6
    mask = inside(xyz, center, RADIUS)
    ids = torch.where(mask)[0]
    original = world[ids]
    p = original.cpu().numpy()
    distance, witness_ids = cKDTree(witness).query(p[:, :3])
    eligible = np.flatnonzero((distance <= .14) & (p[:, 10] >= 1 / 255))
    torch.save(dict(edit_world_ids=ids.cpu(), center=center.cpu(), radius=RADIUS), folder/'region.pt')
    report = dict(anchor=ANCHOR, anchor_pixel=ANCHOR_PIXEL, center=center.cpu().tolist(),
                  anchor_depth=z, radius=RADIUS, world_rows=len(world), region_rows=len(ids),
                  eligible=len(eligible), training_frames=[cam.name for cam in fit],
                  fit_returns=[cam.samples for cam in fit], training_witnesses=len(witness),
                  tolerances=FIT_TOL, max_batch_checks=args.max_checks,
                  isolated_fit=args.isolated_fit)
    if args.prepare_only:
        report['wall_s'] = clock() - t
        print(report, flush=True)
        (folder/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        return
    print(report, flush=True)
    if not args.isolated_fit:
        for cam in fit:
            cam.prepare(world, xyz, radii, mask)
    base_loss = score_fit(fit, original, args.isolated_fit)
    setup = clock() - t
    variants = {'original': original}
    report.update(train_setup_s=setup, runs={})
    metrics = report['runs']
    metrics['original'] = dict(train_s=0., kept=len(original), fit_renders=0)
    for tag in ('pair', 'sheet'):
        variants[tag], metrics[tag] = run(tag, folder, original, ids, fit, p, eligible, witness,
                                          witness_ids, args.max_checks, base_loss, args.isolated_fit)
        print(tag, metrics[tag], flush=True)
    after_runs = clock()
    cams, probes, scan_count = heldout(center, k)
    report['test_frames'] = [cam.name for cam in cams]
    report['test_returns'] = [cam.samples for cam in cams]
    report['probe_scan_range'] = PROBE_FRAMES
    report['probe_scans'] = scan_count
    outside = inside(xyz, center, RADIUS + .28) & ~mask
    context = world[outside].cpu().numpy()
    for cam in cams:
        cam.prepare(world, xyz, radii, mask)
    lpips = LPIPS().cuda().eval()
    report['test_setup_s'] = clock() - after_runs
    pictures = []
    isolated_pictures = []
    for tag, region in variants.items():
        summary, pics, isolated = measure(tag, region, cams, probes, context, lpips, folder)
        metrics[tag].update(summary)
        metrics[tag]['total_s'] = setup + metrics[tag]['train_s'] + report['test_setup_s'] + summary['test_s']
        pictures.append(pics)
        isolated_pictures.append(isolated)
    comparison(cams, pictures, folder/'comparison.png')
    comparison(cams, isolated_pictures, folder/'isolated-comparison.png')
    report['wall_s'] = clock() - t
    (folder/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    with (folder/'metrics.csv').open('w', newline='') as file:
        keys = sorted({key for values in metrics.values() for key in values})
        writer = csv.DictWriter(file, fieldnames=['method', *keys])
        writer.writeheader()
        writer.writerows(dict(method=tag, **values) for tag,values in metrics.items())
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
