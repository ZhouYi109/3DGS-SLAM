"""Run prompted point and 3D Gaussian transfer baselines on the frozen ObChange split."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from gsplat import rasterization
from PIL import Image
from scipy.spatial.transform import Rotation

from ob_rigid_baselines import camera, estimate, fuse, move_assets, point_raster, score


def sync(start):
    torch.cuda.synchronize()
    return perf_counter() - start


def gpu(a, dtype=torch.float32):
    return torch.as_tensor(a, dtype=dtype, device='cuda')


def sam_masks(visits, projects):
    deps = projects / 'GaussianGrouping/mask-deps'
    sys.path[:0] = [str(deps), str(deps / 'Tracking-Anything-with-DEVA')]
    from deva.ext.MobileSAM.setup_mobile_sam import setup_model
    from segment_anything import SamPredictor

    model = setup_model()
    model.load_state_dict(torch.load(projects / 'GaussianGrouping/mobile_sam.pt', weights_only=True, map_location='cpu'))
    predictor = SamPredictor(model.cuda().eval())
    output = []
    for data in visits:
        masks = []
        for i, boxes in enumerate(data['boxes']):
            predictor.set_image(data['rgb'][i])
            mask, confidence = np.zeros((120, 160), np.uint8), np.zeros((120, 160), np.float32)
            for label, box in enumerate(boxes, 1):
                if box[0] >= 0:
                    candidates, scores, _ = predictor.predict(box=box, multimask_output=True)
                    j = int(scores.argmax())
                    region = candidates[j, ::4, ::4] & (scores[j] > confidence)
                    mask[region], confidence[region] = label, scores[j]
            masks.append(mask)
        output.append(np.stack(masks))
    return output


def render(cloud, data, i, colors=None):
    image, alpha, _ = rasterization(
        cloud['means'], cloud['quats'], cloud['scales'], cloud['opacities'],
        cloud['colors'] if colors is None else colors, gpu(np.linalg.inv(data['poses'][i])[None]),
        gpu(data['K'][None]), 160, 120, near_plane=.15, far_plane=8., eps2d=.25, render_mode='RGB+ED',
    )
    return image[0], alpha[0, :, :, 0]


def train_cloud(data, source, steps):
    xyz, rgb, _ = source
    origins = gpu(xyz)
    parameters = [torch.nn.Parameter(t) for t in (origins.clone(), gpu(np.log(np.full((len(xyz), 3), .0035))),
                  gpu(np.tile([1., 0., 0., 0.], (len(xyz), 1))), gpu(np.full(len(xyz), 1.4)),
                  torch.logit(gpu(rgb).clamp(.01, .99)))]
    opt = torch.optim.Adam([{'params': [p], 'lr': lr} for p, lr in zip(parameters, (.00032, .009, .005, .025, .03))])
    position, scale, quat, opacity, color = parameters
    valid = [gpu(np.isfinite(z), torch.bool) for z in data['depth'][:int(data['fit'])]]
    depth = gpu(np.where(np.isfinite(data['depth'][:int(data['fit'])]), data['depth'][:int(data['fit'])], 0))
    target = gpu(data['rgb'][:int(data['fit']), ::4, ::4]) / 255.

    def current():
        return dict(means=position, scales=scale.clamp(-6.9, -3.8).exp(), quats=torch.nn.functional.normalize(quat, dim=1),
                    opacities=opacity.sigmoid(), colors=color.sigmoid())

    rng = np.random.default_rng(259)
    for i in np.resize(np.concatenate([rng.permutation(len(valid)) for _ in range(max(1, (steps + len(valid)-1)//len(valid)))]), steps):
        opt.zero_grad(set_to_none=True)
        image, alpha = render(current(), data, i)
        ok = valid[i]
        loss = ((image[..., :3][ok] - target[i][ok]).abs().mean()
                + 1.2 * (image[..., 3][ok] - depth[i][ok]).abs().clamp(max=.18).mean()
                + .12 * (1. - alpha[ok]).mean() + .8 * (position - origins).abs().mean())
        loss.backward()
        opt.step()
    return {key: value.detach() for key, value in current().items()}


def center_votes(cloud, data, masks, classes):
    xyz = cloud['means'].cpu().numpy()
    votes = np.zeros((len(xyz), classes), dtype=np.float32)
    for i, mask in enumerate(masks):
        pixels, z = camera(data, i).project(xyz)
        ij = np.rint(pixels).astype(int)
        inside = (z > .15) & ((ij >= 0) & (ij < [160, 120])).all(1)
        ids = np.flatnonzero(inside)
        x, y = ij[ids].T
        err = np.abs(data['depth'][i][y, x] - z[ids])
        valid = err <= .024
        votes[ids[valid], mask[y[valid], x[valid]]] += np.exp(-err[valid] / .012)
    return votes.argmax(1)


def flash_votes(cloud, data, masks, classes, projects):
    sys.path.insert(0, str(projects / 'FlashSplat/source'))
    from gaussian_renderer import flashsplat_render
    from render import multi_instance_opt

    cloud_interface = SimpleNamespace(get_xyz=cloud['means'], get_scaling=cloud['scales'], get_rotation=cloud['quats'],
                                     get_opacity=cloud['opacities'][:, None], active_sh_degree=0)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
    votes = gpu(np.zeros((classes, len(cloud['means'])), np.float32))
    fx, fy = data['K'].diagonal()[:2]
    cx, cy = data['K'][:2, 2]
    near, far = .15, 8.
    proj = gpu([[2*fx/160, 0, (2*cx+1)/160-1, 0], [0, 2*fy/120, (2*cy+1)/120-1, 0],
                [0, 0, far/(far-near), -far*near/(far-near)], [0, 0, 1, 0]]).T.contiguous()
    for i, mask in enumerate(masks):
        world = gpu(np.linalg.inv(data['poses'][i]).T.copy())
        view = SimpleNamespace(FoVx=2*np.arctan(80/fx), FoVy=2*np.arctan(60/fy), image_width=160, image_height=120,
                               world_view_transform=world, full_proj_transform=world @ proj,
                               camera_center=gpu(data['poses'][i, :3, 3]))
        observed = flashsplat_render(view, cloud_interface, pipe, gpu([0., 0., 0.]), override_color=cloud['colors'],
                                    gt_mask=gpu(mask, torch.uint8), obj_num=classes-1)['used_count']
        votes += observed
    if not torch.any(votes[1:] > 0):
        raise ValueError('FlashSplat returned no foreground contributions')
    winners = multi_instance_opt(votes, slackness=0.)
    return winners.argmax(dim=0).cpu().numpy()


def transform_cloud(cloud, labels, motions):
    xyz, keep, rotations = move_assets(cloud['means'].cpu().numpy(), labels, motions)
    moved = {key: tensor[keep] for key, tensor in cloud.items()}
    moved['means'] = gpu(xyz)
    added_rotation = Rotation.from_matrix(rotations)
    previous_rotation = Rotation.from_quat(moved['quats'].cpu().numpy()[:, [1, 2, 3, 0]])
    moved['quats'] = gpu((added_rotation * previous_rotation).as_quat()[:, [3, 0, 1, 2]])
    return moved, labels[keep]


def gaussian_raster(cloud, labels, data, i, classes):
    one_hot = torch.nn.functional.one_hot(gpu(labels, torch.long), classes).float()
    image, alpha = render(cloud, data, i, colors=torch.cat((cloud['colors'], one_hot), 1))
    z = torch.where(alpha >= .50, image[..., -1], torch.inf)
    ids = torch.where(alpha >= .50, image[..., 3:-1].argmax(2), 0)
    return tuple(t.cpu().numpy() for t in (image[..., :3], z, ids))


def rgb_scores(samples, data, perceptual):
    metrics = []
    for i, (rgb, _, _) in samples:
        target = data['rgb'][i, ::4, ::4].astype('f4') / 255.
        valid = np.isfinite(data['depth'][i])
        decoded = rgb.astype('f4')
        mse = ((decoded[valid] - target[valid])**2).mean()
        a, b = (np.where(valid[..., None], x, 0.) for x in (decoded, target))

        def blur(field):
            return cv2.GaussianBlur(field, (11, 11), 1.5)

        ma, mb = blur(a), blur(b)
        va, vb, cab = blur(a*a)-ma*ma, blur(b*b)-mb*mb, blur(a*b)-ma*mb
        ssim = ((2*ma*mb+.01**2)*(2*cab+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))
        lp = perceptual(gpu(a.transpose(2, 0, 1)[None])*2-1, gpu(b.transpose(2, 0, 1)[None])*2-1).item()
        metrics.append((-10*np.log10(max(mse, 1e-12)), ssim[valid].mean(), lp))
    return {k: float(v) for k, v in zip(('psnr', 'ssim', 'lpips'), np.mean(metrics, axis=0))}


def publish_views(out, name, samples, data, colors):
    folder = out / name
    folder.mkdir(exist_ok=True)
    for i, (rgb, _, ids) in samples:
        ref = data['rgb'][i, ::4, ::4]
        overlay = np.where(ids[..., None] > 0, .55*ref + .45*colors[ids], ref).astype(np.uint8)
        target = data['truth'][i]
        truth = np.where(target[..., None] > 0, .55*ref + .45*colors[target], ref).astype(np.uint8)
        rgb = np.uint8(np.clip(rgb, 0, 1) * 255)
        Image.fromarray(np.concatenate((truth, overlay, rgb), axis=1)).resize((960, 240)).save(folder / f'{data["indices"][i]:04d}.png')


def main(args):
    start = perf_counter()
    torch.manual_seed(259)
    np.random.seed(259)
    from lpipsPyTorch import LPIPS
    perceptual = LPIPS(net_type='vgg').cuda().eval()
    args.output.mkdir(parents=True, exist_ok=False)
    data = [dict(np.load(args.input / f'visit{j}.npz')) for j in (2, 3)]
    names = json.loads((args.input / 'protocol.json').read_text())['names']
    references = np.load(args.input / 'transforms.npy')
    classes = len(names)
    old, new = data
    persistent = np.flatnonzero(np.isfinite(references[:, 0, 0]))[1:]
    source_assets = np.unique(old['truth'][int(old['fit']):])[1:]
    colors = np.random.default_rng(259).integers(40, 252, (classes, 3), dtype=np.uint8)
    t = perf_counter()
    masks = sam_masks(data, args.projects)
    times = dict(sam_s=sync(t))
    print(f'MobileSAM masks: {times["sam_s"]:.2f} s', flush=True)
    np.savez_compressed(args.output/'fit_masks.npz', old=masks[0], revisit=masks[1])
    t = perf_counter()
    source, target = [fuse(d, m, classes) for d, m in zip(data, masks)]
    times['fusion_s'] = perf_counter() - t
    motion = {}
    pose_details = {}
    for name, colored in [('geometry', False), ('rgbd', True)]:
        t = perf_counter()
        motion[name], pose_details[name] = estimate(source, target, references, names, colored)
        times[f'{name}_icp_s'] = perf_counter() - t
        print(f'{name} ICP: {times[f"{name}_icp_s"]:.2f} s', flush=True)
    t = perf_counter()
    cloud = train_cloud(old, source, args.steps)
    times['gaussian_train_s'] = sync(t)
    print(f'3DGS optimization: {times["gaussian_train_s"]:.2f} s', flush=True)
    torch.save({k: v.cpu() for k, v in cloud.items()}, args.output / 'gaussians.pt')
    arms, eval_timing, failures = {}, {}, {}
    labels_by_arm = {'point': source[2]}
    with torch.no_grad():
        t = perf_counter()
        labels_by_arm['gs_depth_vote'] = center_votes(cloud, old, masks[0], classes)
        times['gs_depth_vote_s'] = sync(t)
        t = perf_counter()
        try:
            labels_by_arm['flashsplat'] = flash_votes(cloud, old, masks[0], classes, args.projects)
        except (ImportError, RuntimeError, ValueError) as e:
            failures['flashsplat'] = str(e)
        times['flashsplat_s'] = sync(t)
        for arm, labels in labels_by_arm.items():
            for phase, d, transform, assets in [('source', old, None, source_assets),
                                                  ('geometry', new, motion['geometry'], persistent),
                                                  ('rgbd', new, motion['rgbd'], persistent),
                                                  ('given_pose', new, references, persistent)]:
                if arm != 'point' and phase == 'geometry':
                    continue
                t = perf_counter()
                if arm == 'point':
                    p, rgb, _ = source
                    kept = np.ones(len(labels), bool)
                    if transform is not None:
                        p, kept, _ = move_assets(p, labels, transform)
                    samples = [(i, point_raster(p, rgb[kept], labels[kept], d, i)) for i in range(int(d['fit']), len(d['poses']))]
                else:
                    c, ids = (cloud, labels) if transform is None else transform_cloud(cloud, labels, transform)
                    samples = [(i, gaussian_raster(c, ids, d, i, classes)) for i in range(int(d['fit']), len(d['poses']))]
                result = score(samples, d, assets) | rgb_scores(samples, d, perceptual)
                result['assets'] = [names[j] for j in assets]
                result['primitives'] = len(p) if arm == 'point' else len(c['means'])
                eval_timing[f'{arm}_{phase}'] = sync(t)
                arms[f'{arm}_{phase}'] = result
                publish_views(args.output, f'{arm}_{phase}', samples, d, colors)
    np.savez_compressed(args.output/'labels.npz', **labels_by_arm)
    np.savez_compressed(args.output/'motions.npz', **motion)
    report = dict(fit_frames=[int(d['fit']) for d in data], heldout_frames=[len(d['poses'])-int(d['fit']) for d in data],
                  frames=[d['indices'].tolist() for d in data], names=names, arms=arms, failures=failures,
                  registration=pose_details, times=times, test_s=eval_timing, wall_s=perf_counter()-start,
                  steps=args.steps, gpu=torch.cuda.get_device_name())
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for key, item in arms.items():
        print(f'{key:26} IoU {item["miou"]:.4f}, hit {item["depth_hit_15mm"]:.4f}, MAE {item["depth_mae_mm"]} mm', flush=True)
    print(json.dumps(dict(registration=pose_details, failures=failures, times=times), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('projects', 'input', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--steps', type=int, default=1000)
    main(parser.parse_args())
