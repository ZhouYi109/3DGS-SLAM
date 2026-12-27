"""Lift prompted TUM training masks into a frozen FastGS scene and replay it."""
import argparse
import base64
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from gsplat import rasterization
from plyfile import PlyData, PlyElement
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary

from exposure_test import rays
from rearrangement_witness import RayStack
from score_tum_rgbd import load_cloud


def sam_predictor(root):
    deps = root/'GaussianGrouping/mask-deps'
    sys.path[:0] = [str(deps), str(deps/'Tracking-Anything-with-DEVA')]
    from deva.ext.MobileSAM.setup_mobile_sam import setup_model
    from segment_anything import SamPredictor

    model = setup_model()
    model.load_state_dict(torch.load(root/'GaussianGrouping/mobile_sam.pt', map_location='cpu', weights_only=True))
    return SamPredictor(model.cuda().eval())


def elapsed(start):
    torch.cuda.synchronize()
    return perf_counter()-start


def open_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def models(data):
    intr, = read_intrinsics_binary(str(data/'sparse/0/cameras.bin')).values()
    fx, fy, cx, cy = intr.params
    k = torch.tensor([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], device='cuda', dtype=torch.float32)
    views = {}
    for camera in read_extrinsics_binary(str(data/'sparse/0/images.bin')).values():
        view = np.eye(4, dtype='f4')
        view[:3, :3], view[:3, 3] = qvec2rotmat(camera.qvec), camera.tvec
        views[camera.name] = torch.as_tensor(view, device='cuda')[None]
    return intr.width, intr.height, k, views


def raster(cloud, view, k, width, height, degree, colors=None, subset=None):
    if colors is not None:
        cloud = dict(cloud, colors=colors)
        degree = None
    if subset is not None:
        cloud = {key: val[subset] for key, val in cloud.items()}
    image, alpha, meta = rasterization(**cloud, viewmats=view, Ks=k, width=width, height=height,
                                       sh_degree=degree, packed=False, eps2d=.3)
    return image[0], alpha[0], meta


def prompt_masks(sam, rgb, boxes):
    sam.set_image(rgb)
    masks = {}
    for label, bounds in boxes.items():
        box = np.asarray(bounds, dtype='f4')
        candidates, scores, _ = sam.predict(box=box, multimask_output=True)
        masks[int(label)] = candidates[np.argmax(scores)]
    return masks


def vote_pixels(meta, depth, phase, blank):
    pixel, gaussian, alpha = rays(meta, phase)
    stack = RayStack(pixel, gaussian, alpha, meta['depths'][0], blank)
    front, _ = stack.arrival(0)
    sensor = depth[stack.pixel]
    trusted = (sensor >= .4) & (sensor <= 5) & ((front-sensor).abs() <= .13)
    target = torch.where(trusted, .5*(front+sensor), front)
    band = torch.clamp(.04+.027*target, max=.13)
    keep = torch.isfinite(front[stack.ray]) & ((stack.depth-target[stack.ray]).abs() <= band[stack.ray])
    before, step = stack.blend(0)
    return stack.pixel[stack.ray[keep]], stack.gaussian[keep], (-step[keep].expm1()*before[keep].exp())


def lift(data, cloud, degree, width, height, k, views, prompts, out, root):
    start = perf_counter()
    sam = sam_predictor(root)
    count = len(prompts['objects'])
    n = len(cloud['means'])
    positive = torch.zeros((count, n), device='cuda')
    total = torch.zeros_like(positive)
    support = torch.zeros_like(positive)
    blank = torch.zeros(n, device='cuda', dtype=torch.long)
    examples = out/'anchors'
    examples.mkdir()
    sam_s, vote_s = 0., 0.
    for i, (name, boxes) in enumerate(prompts['frames'].items()):
        rgb = open_rgb(data/'images'/name)
        step = perf_counter()
        masks = prompt_masks(sam, rgb, boxes)
        sam_s += elapsed(step)
        step = perf_counter()
        with Image.open(data/'anchor_depth'/name) as image:
            depth = torch.as_tensor(np.array(image).astype('f4'), device='cuda').flatten()/5000.
        ctx = {}
        for indice, mask in masks.items():
            x0, y0, x1, y1 = boxes[str(indice)]
            scope = np.zeros_like(mask)
            scope[max(0, y0-18):y1+19, max(0, x0-18):x1+19] = True
            ctx[indice-1] = (torch.as_tensor(mask, device='cuda').flatten(),
                             torch.as_tensor(scope | mask, device='cuda').flatten())
            Image.fromarray(mask.astype('u1')*255).save(examples/f'{Path(name).stem}-{indice}.png')
        _, _, meta = raster(cloud, views[name], k, width, height, degree)
        this_view = torch.zeros_like(positive)
        for phase in (i%4, i%4+4, i%4+8, i%4+12):
            pixels, g, weight = vote_pixels(meta, depth, phase, blank)
            for j, (mask, scope) in ctx.items():
                yes = mask[pixels]
                inside = scope[pixels]
                this_view[j].index_add_(0, g[yes], weight[yes])
                total[j].index_add_(0, g[inside], weight[inside])
        positive += this_view
        support += this_view > .035
        vote_s += elapsed(step)
    probability = positive / total.clamp_min(1e-8)
    confident = (support >= 2) & (positive >= .18) & (probability >= .63)
    scores = torch.where(confident, probability * (positive/(positive+.3)), 0)
    top, indices = scores.topk(2, dim=0)
    accepted = (top[0] > 0) & ((top[0]-top[1]) >= .08)
    label = torch.where(accepted, indices[0]+1, 0)
    np.save(out/'labels.npy', label.cpu().numpy().astype('u1'))
    np.savez_compressed(out/'instance_evidence.npz', positive=positive.cpu().numpy(),
                        total=total.cpu().numpy(), support=support.cpu().numpy())
    return label, dict(segmentation_s=sam_s, vote_s=vote_s, semantic_wall_s=elapsed(start))


def save_rgb(path, image):
    Image.fromarray((255*image.clamp(0, 1)).round().byte().cpu().numpy()).save(path, quality=89)


def export_instances(original_ply, out, cloud, labels, objects):
    vertex = PlyData.read(original_ply)['vertex'].data
    assets = out/'assets'
    assets.mkdir()
    for obj in objects:
        keep = labels == obj['id']
        obj['gaussians'] = int(keep.sum())
        if not obj['gaussians']:
            raise RuntimeError(f"No fitted Gaussians for instance {obj['id']}")
        center = cloud['means'][keep].median(dim=0).values.cpu().numpy()
        obj['origin_world_m'] = center.tolist()
        points = vertex[keep.cpu().numpy()].copy()
        for i, axis in enumerate('xyz'):
            points[axis] -= center[i]
        obj['ply'] = f'assets/instance-{obj["id"]}.ply'
        PlyData([PlyElement.describe(points, 'vertex')], text=False).write(out/obj['ply'])


def export_replay(data, out, cloud, labels, degree, width, height, k, views, frames, objects):
    images = out/'views'
    images.mkdir()
    colors = torch.nn.functional.one_hot(labels, num_classes=len(objects)+1).float()
    palette = [tuple(bytes.fromhex(obj['color'][1:])) for obj in objects]
    records = []
    for name in frames:
        slug = Path(name).stem
        view = views[name]
        rgb, _, _ = raster(cloud, view, k, width, height, degree)
        mass, alpha, _ = raster(cloud, view, k, width, height, None, colors=colors)
        best, index = mass[..., 1:].max(-1)
        ids = torch.where((best >= .24) & (best >= .51*alpha[..., 0]), index+1, 0).byte().cpu().numpy()
        save_rgb(images/f'{slug}-map.jpg', rgb)
        with Image.open(data/'images'/name) as image:
            image.convert('RGB').save(images/f'{slug}-capture.jpg', quality=89)
        visible = []
        for j, obj in enumerate(objects, 1):
            area = int((ids == j).sum())
            visible.append(area)
            if area < 30:
                continue
            layer = np.zeros((height, width, 4), dtype='u1')
            layer[ids == j] = (*palette[j-1], 130)
            Image.fromarray(layer).save(images/f'{slug}-mask-{j}.png')
            keep = labels == obj['id']
            alone, _, _ = raster(cloud, view, k, width, height, degree, subset=keep)
            hidden, _, _ = raster(cloud, view, k, width, height, degree, subset=~keep)
            save_rgb(images/f'{slug}-object-{j}.jpg', alone)
            save_rgb(images/f'{slug}-hidden-{j}.jpg', hidden)
        pointer = np.ascontiguousarray(ids[4::8, 4::8])
        records.append(dict(stem=slug, visible=visible, hit=base64.b64encode(pointer).decode('ascii')))
    return records


@torch.no_grad()
def main(root, data, model, prompts_path, out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    prompts = json.loads(prompts_path.read_text(encoding='utf-8'))
    train, test = [(data/f'{split}.txt').read_text().splitlines() for split in ('train', 'test')]
    assert set(prompts['frames']) <= set(train) and not set(train) & set(test)
    width, height, k, views = models(data)
    assert width == 640 and height == 480
    cloud, degree = load_cloud(model)
    labels, times = lift(data, cloud, degree, width, height, k, views, prompts, out, root)
    objects = prompts['objects']
    export_instances(model, out, cloud, labels, objects)
    when = perf_counter()
    records = export_replay(data, out, cloud, labels, degree, width, height, k, views, test, objects)
    data_out = dict(width=width, height=height, frames=records, objects=objects, hit_stride=8,
                    anchors=len(prompts['frames']), frame_count=len(test), source_count=len(labels))
    data_out['asset_bytes'] = {
        obj['ply']: base64.b64encode((out/obj['ply']).read_bytes()).decode('ascii')
        for obj in objects
    }
    (out/'replay.js').write_text('window.replay = '+json.dumps(data_out, ensure_ascii=False)+';\n', encoding='utf-8')
    summary = dict(objects=objects, source_count=len(labels), training_anchors=len(prompts['frames']),
                   rendered_test_frames=len(test), labelled_gaussians=int((labels > 0).sum()),
                   visible_frames={str(obj['id']): sum(f['visible'][i] >= 30 for f in records)
                                   for i, obj in enumerate(objects)},
                   export_s=elapsed(when), wall_s=elapsed(start), **times)
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'data', 'model', 'prompts', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.root, args.data, args.model, args.prompts, args.out)
