"""Render every backend's PLY with one RGB and metric-depth evaluator."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from gsplat import rasterization
from lpipsPyTorch import LPIPS
from plyfile import PlyData
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
from utils.image_utils import ImageMetrics


def tensor(data):
    return torch.as_tensor(data, device='cuda', dtype=torch.float32)


def load_cloud(path):
    ply = PlyData.read(path)
    if 'f_rest_exponent' in ply:
        from scene.gaussian_model import GaussianModel

        model = GaussianModel()
        model.load_ply(str(path))
        return dict(means=model.get_xyz, quats=model.get_rotation, scales=model.get_scaling,
                    opacities=model.get_opacity.flatten(), colors=model.get_features), model.active_sh_degree

    cloud = ply['vertex'].data

    def fields(names):
        return tensor(np.stack([cloud[name] for name in names], axis=1))

    rest = sorted((name for name in cloud.dtype.names if name.startswith('f_rest_')),
                  key=lambda name: int(name.rsplit('_', 1)[1]))
    color = fields(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]
    if rest:
        color = torch.cat((color, fields(rest).reshape(len(cloud), 3, -1).transpose(1, 2)), dim=1)
    degree = math.isqrt(color.shape[1]) - 1
    assert color.shape[1] == (degree+1)**2
    scene = dict(means=fields(['x', 'y', 'z']),
                 quats=torch.nn.functional.normalize(fields([f'rot_{i}' for i in range(4)]), dim=1),
                 scales=fields([f'scale_{i}' for i in range(3)]).exp(),
                 opacities=fields(['opacity']).flatten().sigmoid(), colors=color)
    return scene, degree


def load_native(directory, frame):
    with np.load(directory / f"{Path(frame).stem}.npz") as arrays:
        rgb = torch.as_tensor(arrays["rgb"], device="cuda")
        return rgb, tensor(arrays["depth"]), tensor(arrays["alpha"])


@torch.no_grad()
def main(data, model, output, native=False):
    protocol = json.loads((data/'protocol.json').read_text())
    names = (data/'test.txt').read_text().splitlines()
    train = (data/'train.txt').read_text().splitlines()
    assert len(names) == protocol['test'] and len(train) == protocol['train'] and not set(names) & set(train)
    cameras = {view.name: view for view in read_extrinsics_binary(str(data/'sparse/0/images.bin')).values()}
    intr, = read_intrinsics_binary(str(data/'sparse/0/cameras.bin')).values()
    fx, fy, cx, cy = intr.params
    k = tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])[None]
    if native:
        gaussians = json.loads((model / "model.json").read_text())["gaussians"]
    else:
        scene, degree = load_cloud(model)
        gaussians = len(scene["means"])
    metric = ImageMetrics(LPIPS().cuda().eval())
    rows = []
    near, far = protocol['depth_range']
    for name in names:
        if native:
            rgb, prediction, alpha = load_native(model, name)
        else:
            camera = cameras[name]
            view = torch.eye(4, device='cuda')
            view[:3, :3] = tensor(qvec2rotmat(camera.qvec))
            view[:3, 3] = tensor(camera.tvec)
            rendered, opacity, _ = rasterization(**scene, viewmats=view[None], Ks=k,
                                                  width=intr.width, height=intr.height, sh_degree=degree,
                                                  packed=True, render_mode='RGB+ED', eps2d=.3)
            rgb = (255*rendered[0, ..., :3].clamp(0, 1)).round().byte()
            prediction = rendered[0, ..., 3]
            alpha = opacity[0, ..., 0]
        with Image.open(data/'images'/name) as image:
            color = torch.as_tensor(np.array(image.convert('RGB')), device='cuda')
        metric.add([(rgb.permute(2, 0, 1), color.permute(2, 0, 1))])
        with Image.open(data/'test_depth'/name) as image:
            gt = tensor(np.array(image).astype('f4')) / protocol['depth_scale']
        valid = (gt >= near) & (gt <= far)
        covered = (alpha >= .5) & torch.isfinite(prediction) & (prediction > 0)
        error = (torch.where(covered, prediction, far) - gt).abs()[valid]
        rows.append(dict(frame=name, valid=int(valid.sum()), covered=int((covered & valid).sum()),
                         abs_m=float(error.sum()), squared_m2=float(error.square().sum())))
    scores = metric.per_view_scores()
    for i, row in enumerate(rows):
        row.update({key: float(values[i]) for key, values in scores.items()})
    with (output/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    n = sum(row['valid'] for row in rows)
    summary = dict(train=len(train), test=len(names), gaussians=gaussians, valid_depth_pixels=n,
                   depth_mae_m=sum(row['abs_m'] for row in rows)/n,
                   depth_rmse_m=math.sqrt(sum(row['squared_m2'] for row in rows)/n),
                   depth_coverage=sum(row['covered'] for row in rows)/n,
                   **{key: float(values.mean()) for key, values in scores.items()})
    (output/'metrics.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--native', action='store_true', help='Read native rendered RGB, depth, and alpha from NPZs')
    args = parser.parse_args()
    main(args.data, args.model, args.output, args.native)
