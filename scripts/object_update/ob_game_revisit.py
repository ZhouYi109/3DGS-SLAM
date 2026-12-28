"""Replay the E261 fit views through GaME and score independent RGB-D views."""

import argparse
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

from ob_rigid_baselines import point_raster
from run_ob_baselines import gpu, rgb_scores, sync


class Replay:
    start_frame = 0

    def __init__(self, data, instances, name, scale):
        self.data = data
        self.instances = instances
        self.run_id = name
        self.scale = scale
        self.order = np.argsort(data["times"][:int(data["fit"])])

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        i = self.order[index]
        depth = self.data["depth"][i]
        pose = self.data["poses"][i].copy()
        pose[:3, 3] *= self.scale
        labels = self.instances[i]
        objects = np.unique(labels)
        masks = labels[None] == objects[objects != 0, None, None]
        return dict(color=self.data["rgb"][i, ::4, ::4].copy(),
                    depth=np.where(np.isfinite(depth), depth*self.scale, 0).astype(np.float32),
                    masks=torch.from_numpy(masks), pose=np.linalg.inv(pose).astype(np.float32),
                    intrinsics=self.data["K"].astype(np.float32))


@torch.no_grad()
def render_visit(model, data, scale):
    from src.flashsplat.gaussian_renderer import flashsplat_render
    from src.utils.utils import flashsplat_cam, flashsplat_pipe

    samples = []
    for i in range(int(data["fit"]), len(data["depth"])):
        rgb = gpu(data["rgb"][i, ::4, ::4]).permute(2, 0, 1)/255
        pose = data["poses"][i].copy()
        pose[:3, 3] *= scale
        camera = flashsplat_cam(rgb, gpu(np.zeros(rgb.shape[1:], dtype=np.float32)), None,
                                data["K"], torch.from_numpy(np.linalg.inv(pose).astype(np.float32)), i)
        render = flashsplat_render(camera, model, flashsplat_pipe(), torch.zeros(3, device="cuda"), obj_num=1)
        depth = torch.where(render["alpha"].squeeze() >= .5, render["depth"].squeeze()/scale, torch.inf)
        samples.append((i, (render["render"].permute(1, 2, 0).cpu().numpy(), depth.cpu().numpy(), None)))
    return samples


def score_revisit(before, after, data, target, old_asset, output):
    output.mkdir(parents=True, exist_ok=True)
    totals = np.zeros(7, dtype=np.int64)
    error_sum = 0.
    covered_count = 0
    for (i, (_, old, _)), (_, (rgb, depth, _)) in zip(before, after, strict=True):
        real, truth = data["depth"][i], data["truth"][i]
        valid = np.isfinite(real)
        safe = np.where(valid, real, 0)
        bg = valid & (truth == 0)
        fg = valid & (truth == target)
        old_hit = np.abs(old-safe) <= .015
        hit = np.abs(depth-safe) <= .015
        _, footprint, _ = point_raster(old_asset, np.zeros_like(old_asset), np.ones(len(old_asset)), data, i)
        footprint = cv2.erode(footprint.astype("float32"), np.ones((3, 3), np.uint8))
        exposed = bg & (footprint + .015 < real)
        totals += [bg.sum(), (bg & hit).sum(), (bg & old_hit & ~hit).sum(), exposed.sum(),
                   (exposed & (depth + .015 < real)).sum(), fg.sum(), (fg & hit).sum()]
        error = np.abs(depth-safe)
        covered = fg & np.isfinite(depth)
        error_sum += error[covered].sum()
        covered_count += int(covered.sum())
        error_rgb = np.uint8(np.clip(error/.10, 0, 1)*255)
        colors = cv2.applyColorMap(error_rgb, cv2.COLORMAP_TURBO)[..., ::-1]
        colors[~valid] = 0
        Image.fromarray(np.concatenate((data["rgb"][i, ::4, ::4], np.uint8(np.clip(rgb, 0, 1)*255), colors), 1)).resize((960, 240)).save(
            output / f'{data["indices"][i]:04}.png')
    keys = ("background_rays", "background_hit_15mm", "background_new_bad_rays", "old_exposed_rays",
            "old_residual_rays", "foreground_rays", "foreground_hit_15mm")
    return dict(zip(keys, totals.tolist(), strict=True),
                foreground_depth_mae_mm=float(1000*error_sum/covered_count) if covered_count else None,
                foreground_covered=covered_count)


def main(projects, output):
    start = perf_counter()
    upstream = projects / "GaME/upstream"
    sys.path.insert(0, str(upstream))
    from src.entities.game import GaME
    from src.utils import utils
    from lpipsPyTorch import LPIPS

    if not hasattr(utils.o3d, "cuda"):
        # The standard Open3D CPU wheel exposes the identical pinhole constructor here.
        from types import SimpleNamespace
        utils.o3d.cuda = SimpleNamespace(pybind=SimpleNamespace(camera=utils.o3d.camera))
    random.seed(267)
    np.random.seed(267)
    torch.manual_seed(267)
    parent = projects / "ObjectUpdate/runs/E259"
    visits = [dict(np.load(parent / "input" / f"visit{i}.npz")) for i in (2, 3)]
    target = json.loads((parent / "input/protocol.json").read_text())["names"].index("004_sugar_box")
    old_asset = np.load(projects / "COB-GS/Kitchen-scene2-0-004_sugar_box.npz")["xyz"]
    config = yaml.safe_load((upstream / "configs/flat/flat.yaml").read_text())["game"]
    # Inputs already are the frozen keyframes. Keep chronological order in both visits.
    # At scale 10, the shared 15-mm threshold corresponds to 0.15 scene units.
    config.update(keyframe_translation_diff=-1., depth_change_threshold=.15)
    scale = config["scale"]
    with np.load(projects / "ObjectUpdate/runs/E260/sam2-v2/fit_masks.npz") as fit:
        source = Replay(visits[0], fit["old"], "source", scale)
        revisit = Replay(visits[1], fit["revisit"], "revisit", scale)
    lpips = LPIPS(net_type="vgg").cuda().eval()
    model = GaME(config, wandb_online=False)
    output.mkdir(parents=True, exist_ok=False)
    t = perf_counter()
    model.train(source, output)
    source_s = sync(t)
    source_count = len(model.gaussian_model.get_xyz)
    t = perf_counter()
    old_render = render_visit(model.gaussian_model, visits[1], scale)
    control_s = sync(t)
    t = perf_counter()
    model.train(revisit, output)
    revisit_s = sync(t)
    t = perf_counter()
    revised = render_visit(model.gaussian_model, visits[1], scale)
    test_render_s = sync(t)
    metrics = score_revisit(old_render, revised, visits[1], target, old_asset, output)
    metrics.update(rgb_scores(revised, visits[1], lpips))
    test_s = sync(t)
    before = score_revisit(old_render, old_render, visits[1], target, old_asset, output / "initial")
    initial_rgb = rgb_scores(old_render, visits[1], lpips)
    summary = dict(before=before | initial_rgb, metrics=metrics, source_s=source_s, revisit_s=revisit_s,
                   test_s=test_s, test_render_s=test_render_s, control_render_s=control_s, wall_s=sync(start),
                   source_gaussians=source_count, final_gaussians=len(model.gaussian_model.get_xyz),
                   fit_frames=[len(source), len(revisit)], test_frames=len(revised),
                   keyframes=len(model.keyframes), ignored_frames=sorted(model.ignored_frames))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
