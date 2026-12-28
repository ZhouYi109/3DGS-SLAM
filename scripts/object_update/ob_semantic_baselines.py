"""Compare semantic assets on the frozen E259 cloud, poses, and ObChange split."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from ob_rigid_baselines import fuse, score
from run_ob_baselines import flash_votes, gaussian_raster, gpu, publish_views, rgb_scores, sync, transform_cloud


def grouping_camera(data, index):
    fx, fy = data['K'].diagonal()[:2]
    cx, cy = data['K'][:2, 2]
    near, far = .15, 8.
    projection = gpu([[2*fx/160, 0, (2*cx+1)/160-1, 0], [0, 2*fy/120, (2*cy+1)/120-1, 0],
                      [0, 0, far/(far-near), -far*near/(far-near)], [0, 0, 1, 0]]).T.contiguous()
    world = gpu(np.linalg.inv(data['poses'][index]).T.copy())
    return SimpleNamespace(FoVx=2*np.arctan(80/fx), FoVy=2*np.arctan(60/fy), image_width=160, image_height=120,
                           world_view_transform=world, full_proj_transform=world @ projection,
                           camera_center=gpu(data['poses'][index, :3, 3]))


def gaussian_grouping(cloud, data, masks, classes, steps, projects):
    """Official identity rasterizer and neighborhood loss with frozen geometry."""
    sys.path.insert(0, str(projects / 'GaussianGrouping/source'))
    from gaussian_renderer import render as grouping_render
    from utils.loss_utils import loss_cls_3d

    torch.manual_seed(260)
    n = len(cloud['means'])
    identities = nn.Parameter(torch.zeros((n, 1, 16), device='cuda'))
    classifier = nn.Conv2d(16, classes, 1, device='cuda')
    opt = torch.optim.Adam([dict(params=[identities], lr=.0025), dict(params=classifier.parameters(), lr=.0005)])
    model = SimpleNamespace(get_xyz=cloud['means'], get_opacity=cloud['opacities'][:, None], get_scaling=cloud['scales'],
                            get_rotation=cloud['quats'], get_objects=identities, active_sh_degree=0,
                            get_features=((cloud['colors']-.5)/.28209479177387814)[:, None, :])
    cameras = [grouping_camera(data, i) for i in range(len(masks))]
    valid = [gpu(np.isfinite(depth), torch.bool) for depth in data['depth'][:len(masks)]]
    target = gpu(masks, torch.long)
    pipeline = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    background = gpu([0, 0, 0])
    rng = np.random.default_rng(260)
    for step in range(steps):
        if step % len(cameras) == 0:
            order = rng.permutation(len(cameras))
        i = order[step % len(cameras)]
        opt.zero_grad(set_to_none=True)
        feature = grouping_render(cameras[i], model, pipeline, background)['render_object']
        logits = classifier(feature).permute(1, 2, 0)
        loss = nn.functional.cross_entropy(logits[valid[i]], target[i][valid[i]]) / np.log(classes)
        if step % 2 == 0:
            prob = classifier(identities.permute(2, 0, 1)).squeeze(-1).T.softmax(dim=1)
            loss = loss + loss_cls_3d(cloud['means'], prob, k=5, lambda_val=2., max_points=300000, sample_size=1000)
        loss.backward()
        opt.step()
    with torch.no_grad():
        labels = classifier(identities.permute(2, 0, 1)).squeeze(-1).argmax(0).cpu().numpy()
    return labels, {'identities': identities.detach().cpu(), 'classifier': {k: v.cpu() for k, v in classifier.state_dict().items()}}


def sam2_masks(visits, projects):
    """Run the official SAM 2.1 image predictor with the E259 fit boxes."""
    project = projects / 'SAM2'
    sys.path[:0] = [str(project / 'source'), str(project / 'python')]
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_s.yaml', project/'sam2.1_hiera_small.pt',
                                              device='cuda', apply_postprocessing=False))
    result = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for data in visits:
            masks = []
            for i, boxes in enumerate(data['boxes']):
                predictor.set_image(data['rgb'][i])
                mask, confidence = np.zeros((120, 160), np.uint8), np.zeros((120, 160), np.float32)
                for label, box in enumerate(boxes, 1):
                    if box[0] < 0:
                        continue
                    candidates, scores, _ = predictor.predict(box=box.astype('f4'), multimask_output=True)
                    winner = int(scores.argmax())
                    region = (candidates[winner, ::4, ::4] > .5) & (scores[winner] > confidence)
                    mask[region], confidence[region] = label, scores[winner]
                masks.append(mask)
            result.append(np.stack(masks))
    return result


def score_semantics(out, cloud, labels, visits, motion, reference, names, perceptual, refitted=None):
    old, new = visits
    static_classes = sorted(set(np.unique(old['truth'][int(old['fit']):])) - {0})
    persistent = np.flatnonzero(np.isfinite(reference[:, 0, 0]))[1:]
    colors = np.random.default_rng(259).integers(40, 252, (len(names), 3), dtype=np.uint8)
    cases = [('source', old, None, static_classes), ('rgbd', new, motion, persistent),
             ('given_pose', new, reference, persistent)]
    if refitted is not None:
        cases.append(('refitted_pose', new, refitted, persistent))
    arms, times = {}, {}
    for phase, data, transforms, assets in cases:
        start = perf_counter()
        splats, ids = (cloud, labels) if transforms is None else transform_cloud(cloud, labels, transforms)
        samples = [(i, gaussian_raster(splats, ids, data, i, len(names))) for i in range(int(data['fit']), len(data['depth']))]
        arms[phase] = score(samples, data, assets) | rgb_scores(samples, data, perceptual)
        arms[phase].update(primitives=len(ids), assets=[names[j] for j in assets])
        times[phase] = sync(start)
        publish_views(out, phase, samples, data, colors)
    return arms, times


def main(args):
    start = perf_counter()
    from lpipsPyTorch import LPIPS

    source = args.parent / 'result-v2'
    input_dir = args.parent / 'input'
    visits = [dict(np.load(input_dir / f'visit{j}.npz')) for j in (2, 3)]
    reference = np.load(input_dir / 'transforms.npy')
    names = json.loads((input_dir / 'protocol.json').read_text())['names']
    cloud = torch.load(source / 'gaussians.pt', map_location='cuda', weights_only=True)
    masks = np.load(source / 'fit_masks.npz')['old']
    motion = np.load(source / 'motions.npz')['rgbd']
    args.output.mkdir(parents=True, exist_ok=False)
    perceptual = LPIPS(net_type='vgg').cuda().eval()
    mask_time, pose_details, new_motion, extra = 0., None, None, {}
    t = perf_counter()
    if args.method == 'grouping':
        labels, states = gaussian_grouping(cloud, visits[0], masks, len(names), args.steps, args.projects)
        torch.save(states, args.output / 'semantics.pt')
    elif args.method == 'saga':
        from ob_saga_affinity import fit_saga
        labels, extra = fit_saga(cloud, visits[0], masks, len(names), args.steps)
    else:
        masks = sam2_masks(visits, args.projects)
        mask_time = sync(t)
        np.savez_compressed(args.output / 'fit_masks.npz', old=masks[0], revisit=masks[1])
        t = perf_counter()
        with torch.no_grad():
            labels = flash_votes(cloud, visits[0], masks[0], len(names), args.projects)
    train_time = sync(t)
    if args.method == 'sam2':
        from ob_rigid_baselines import estimate
        t = perf_counter()
        source, target = [fuse(d, segmentation, len(names)) for d, segmentation in zip(visits, masks, strict=True)]
        new_motion, pose_details = estimate(source, target, reference, names, colored=True)
        extra['rgbd_pose_s'] = perf_counter() - t
        np.save(args.output / 'rgbd_motion.npy', new_motion)
    np.save(args.output / 'labels.npy', labels)
    with torch.no_grad():
        arms, test = score_semantics(args.output, cloud, labels, visits, motion, reference, names, perceptual, new_motion)
    if not np.any(labels > 0):
        raise RuntimeError('The method did not return a foreground asset')
    report = dict(method=args.method, arms=arms, fit_frames=[int(d['fit']) for d in visits],
                  test_frames=[len(d['depth'])-int(d['fit']) for d in visits], frames=[d['indices'].tolist() for d in visits],
                  sem_train_s=train_time, masks_s=mask_time, test_s=test, wall_s=perf_counter()-start,
                  steps=args.steps if args.method != 'sam2' else None, pose_details=pose_details, extra=extra)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for key, item in arms.items():
        print(f'{args.method:8} {key:13} IoU {item["miou"]:.4f}, hit {item["depth_hit_15mm"]:.4f}, '
              f'MAE {item["depth_mae_mm"]} mm', flush=True)
    print(f'semantic {train_time:.3f} s, masks {mask_time:.3f} s, wall {report["wall_s"]:.3f} s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['grouping', 'saga', 'sam2'])
    for name in ('projects', 'parent', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--steps', type=int, default=2000)
    main(parser.parse_args())
