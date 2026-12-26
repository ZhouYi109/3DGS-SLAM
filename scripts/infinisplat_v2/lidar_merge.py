"""MID360 E057: depth calibration against FAST-LIVO2 body-frame scans."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from gsplat import rasterization
from merge_fast import transform, gpu, world_points, splats, ownership, save
from run import read_fast_cameras
from eval_world import evaluate


def load_scans(data, runs, keys):
    names = (data/'frames.txt').read_text().splitlines()
    original = np.loadtxt(runs/'mid360-qvaD37Ef/imu.tum')
    replay = np.loadtxt(runs/'E060/pcd/lidar_poses.txt')
    assert np.array_equal(original[:, 0], replay[:, 0])
    stamps = {r['file']: int(r['stamp_ns'])*1e-9+.0004
              for r in csv.DictReader((data.parent/'E038-raw/frames.csv').open())}
    assert np.max(np.abs(original[:, 0]-[stamps[n] for n in names])) < 1e-6
    scans = {}
    for n, pose in zip(names, original, strict=True):
        if n not in keys:
            continue
        raw = (runs/f'E060/pcd/{pose[0]:.6f}.pcd').read_bytes()
        header, body = raw.split(b'DATA binary\n', 1)
        assert b'FIELDS x y z intensity normal_x normal_y normal_z curvature' in header
        xyz = np.frombuffer(body, '<f4').reshape(-1, 8)[:, :3]
        scans[n] = Rotation.from_quat(pose[4:]).apply(xyz)+pose[1:4]
    return scans


def samples(scan, pose, k, wh):
    xyz = (scan-pose[:3, 3]) @ pose[:3, :3]
    xyz = xyz[(xyz[:, 2] > 1) & (xyz[:, 2] < 40)]
    uv = np.floor((xyz @ k.T)[:, :2]/xyz[:, 2:]).astype(int)
    valid = ((uv >= 0) & (uv < wh)).all(1)
    u, v = uv[valid].T
    depth = np.full(wh[::-1], np.inf, np.float32)
    np.minimum.at(depth, (v, u), xyz[valid, 2])
    return depth


def render_depth(p, view, k, wh, near):
    depth, alpha, meta = rasterization(**splats(p), viewmats=view, Ks=k, width=wh[0],
        height=wh[1], sh_degree=0, eps2d=.01, near_plane=near, packed=True,
        rasterize_mode='classic', camera_model='pinhole', render_mode='ED')
    del meta
    return depth[..., 0], alpha[..., 0]


def calibrate(p, poses, k, depth, wh, near):
    view = gpu(np.linalg.inv(poses))
    z, a = render_depth(p, view, gpu(k), wh, near)
    rows, cols = torch.meshgrid(torch.arange(wh[1], device='cuda'),
                                torch.arange(wh[0], device='cuda'), indexing='ij')
    hold = ((rows*7+cols*13) % 5 == 0)
    valid = torch.isfinite(depth) & (z > 0) & (a > .85)
    fit = valid & ~hold
    ratios = [torch.median(d[m]/pred[m]) for d, pred, m in zip(depth, z, fit) if m.sum() >= 30]
    if len(ratios) < 2:
        raise ValueError('Insufficient LiDAR support')
    factor = float(np.median(torch.stack(ratios).cpu().numpy()))
    center = gpu(poses[:, :3, 3].mean(0))
    p[:, :3] = (p[:, :3]-center)*factor+center
    p[:, 7:10] *= factor
    after, alpha = render_depth(p, view, gpu(k), wh, near)
    test = valid & hold & (alpha > .85)
    errors = torch.stack([(pred[test]/depth[test]-1).abs() for pred in (z, after)])
    return p, errors.cpu().numpy(), dict(factor=factor, fit=int(fit.sum()), test=int(test.sum()),
        before=float(errors[0].median()), after=float(errors[1].median()))


@torch.inference_mode()
def main(data, base, runs, out):
    start = perf_counter()
    torch.set_num_threads(2)
    plan = json.loads((base/'protocol.json').read_text())
    wh = json.loads((base/'summary.json').read_text())['processed_wh']
    groups = plan['submaps']
    keys = [n for g in groups for n in g['keys']]
    poses = read_fast_cameras(data, keys)[0].reshape(len(groups), -1, 4, 4)
    scans = load_scans(data, runs, set(keys))
    folders = [base/f'submap-{i:03}' for i in range(len(groups))]
    ks = np.stack([np.load(f/'scene.npz')['intrinsics'] for f in folders])
    blocks, stats, scales, errors = [], [], [], []
    out.mkdir(parents=True, exist_ok=True)
    for i, g in enumerate(groups):
        with np.load(folders[i]/'scene.npz') as scene:
            tr = transform(scene, poses[i])
            p = world_points(scene, tr)
        scales.append(tr[1])
        depth = gpu(np.stack([samples(scans[n], pose, k, wh)
                              for n, pose, k in zip(g['keys'], poses[i], ks[i], strict=True)]))
        p, err, row = calibrate(p, poses[i], ks[i], depth, wh, plan['near_plane']*tr[1])
        errors.append(err)
        stats.append(row)
        blocks.append(p[ownership(p, i, poses, ks, wh, 5.)])
        if i % 10 == 0:
            print(i, row, len(blocks[-1]), flush=True)
    merged = torch.cat(blocks)
    del blocks
    assert torch.isfinite(merged).all()
    e = np.concatenate(errors, 1)
    torch.cuda.synchronize()
    info = dict(merge_s=perf_counter()-start, meters_per_unit=scales, gaussians=len(merged),
                median_abs_rel=np.median(e, 1).tolist(), samples=e.shape[1], calibration=stats)
    torch.save(merged.cpu(), out/'world.pt')
    info['with_save_s'] = perf_counter()-start
    save(out/'merge.json', info)
    print('depth', info['median_abs_rel'], len(merged), flush=True)
    evaluate(data, base, out, merged, info, plan, wh, start)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
