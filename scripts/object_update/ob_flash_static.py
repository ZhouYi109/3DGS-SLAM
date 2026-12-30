"""Run FlashSplat on the Gaussian Grouping authors' full Ramen checkpoint."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.utils import save_image
from gsplat import rasterization

from gaussian_renderer import flashsplat_render
from render import id2rgb, multi_instance_opt
from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from utils.camera_utils import loadCam
from utils.graphics_utils import fov2focal


def render_labels(camera, cloud, one_hot, palette):
    height, width = camera.image_height, camera.image_width
    focal_x, focal_y = fov2focal(camera.FoVx, width), fov2focal(camera.FoVy, height)
    intrinsics = one_hot.new_tensor([[focal_x, 0, width / 2], [0, focal_y, height / 2], [0, 0, 1]])
    votes, _, _ = rasterization(
        cloud.get_xyz, cloud.get_rotation, cloud.get_scaling, cloud.get_opacity.flatten(),
        one_hot, camera.world_view_transform.T[None].contiguous(), intrinsics[None], width, height,
        near_plane=camera.znear, far_plane=camera.zfar, eps2d=.3, channel_chunk=16,
    )
    winning = votes[0].argmax(-1)
    return palette[winning].permute(2, 0, 1), winning


@torch.no_grad()
def main(dataset, ply, output):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    scene = readColmapSceneInfo(str(dataset), "images", False, "object_mask")
    fit_names = {p.stem for p in (dataset / "images_train").iterdir() if p.is_file()}
    fit = [c for c in scene.train_cameras if c.image_name in fit_names]
    test = [c for c in scene.train_cameras if c.image_name not in fit_names]
    if len(fit) != 131 or len(test) != 4:
        raise ValueError("The official Ramen split must contain 131 train and 4 test views")
    masks = [np.asarray(camera.objects) for camera in fit]
    if any(mask.ndim != 2 for mask in masks):
        raise ValueError("Expected integer Ramen instance masks")
    num_objects = max(int(mask.max()) for mask in masks) + 1
    cloud = GaussianModel(3)
    cloud.load_ply(str(ply))
    black = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    options = SimpleNamespace(resolution=1, data_device="cuda")
    accumulated = torch.zeros((num_objects + 1, len(cloud.get_xyz)), device="cuda")
    torch.cuda.synchronize()
    stage = perf_counter()
    for index, info in enumerate(fit):
        camera = loadCam(options, index, info, 1)
        votes = flashsplat_render(camera, cloud, pipe, black, gt_mask=camera.objects.cuda(),
                                  obj_num=num_objects)["used_count"]
        accumulated.add_(votes)
    winners = multi_instance_opt(accumulated, slackness=0.0)
    strength, labels = winners.max(dim=0)
    # Zero is predicted background; -1 means no instance won the objective.
    labels = torch.where(strength > 0, labels, -1)
    torch.cuda.synchronize()
    assignment_s = perf_counter() - stage
    np.save(output / "labels.npy", labels.cpu().numpy().astype("int16"))
    palette = np.vstack(([116, 116, 116], [42, 42, 42],
                         [id2rgb(i) for i in range(1, num_objects + 1)]))
    ids, index = torch.unique(labels, sorted=True, return_inverse=True)
    distinct_colors = torch.tensor(palette, dtype=torch.float32, device="cuda")[ids + 1] / 255
    one_hot = cloud.get_xyz.new_zeros((len(labels), len(ids))).scatter_(1, index[:, None], 1)
    white = torch.ones_like(cloud.get_xyz)
    stage = perf_counter()
    frames = []
    for index, info in enumerate(test):
        camera = loadCam(options, index, info, 1)
        observed = camera.original_image[:3].clamp(0, 1)
        rgb = flashsplat_render(camera, cloud, pipe, black)["render"].clamp(0, 1)
        semantic, winning = render_labels(camera, cloud, one_hot, distinct_colors)
        coverage = flashsplat_render(camera, cloud, pipe, black, override_color=white)["render"][0]
        mse = (observed - rgb).square().mean()
        frames.append(dict(camera=info.image_name, psnr=float(-10 * mse.log10()),
                           alpha_ge_05=float((coverage >= .5).float().mean()),
                           alpha_lt_005=float((coverage < .05).float().mean()),
                           unresolved=float((ids[winning] < 0).float().mean())))
        for suffix, image in (("input", observed), ("rgb", rgb), ("instances", semantic)):
            save_image(image.clamp(0, 1), output / f"{info.image_name}_{suffix}.png")
    torch.cuda.synchronize()
    summary = dict(gaussians=len(labels), foreground_gaussians=int((labels > 0).sum()),
                   unknown_gaussians=int((labels < 0).sum()), foreground_groups=len(labels[labels > 0].unique()),
                   train=len(fit), test=len(test), assignment_s=assignment_s,
                   evaluation_s=perf_counter() - stage, wall_s=perf_counter() - start, frames=frames)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("ply", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
