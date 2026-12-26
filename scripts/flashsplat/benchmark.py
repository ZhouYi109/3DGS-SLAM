"""Time upstream FlashSplat on a frozen MID360 map and its existing masks."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.transforms.functional import to_pil_image

from gaussian_renderer import flashsplat_render
from render import multi_instance_opt
from scene.cameras import MiniCam
from scene.colmap_loader import (
    qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary,
)
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2


def camera(record, intrinsics):
    if intrinsics.model != "PINHOLE":
        raise ValueError(f"Expected PINHOLE, got {intrinsics.model}")
    width, height = intrinsics.width, intrinsics.height
    fx, fy, cx, cy = intrinsics.params
    if not np.allclose([cx, cy], [width / 2, height / 2]):
        raise ValueError("This adapter expects the centered E038 camera")
    fovx, fovy = focal2fov(fx, width), focal2fov(fy, height)
    world = torch.from_numpy(getWorld2View2(
        qvec2rotmat(record.qvec).T, record.tvec)).T.cuda()
    near, far = 0.01, 100.0
    proj = getProjectionMatrix(znear=near, zfar=far, fovX=fovx, fovY=fovy).T.cuda()
    return MiniCam(width, height, fovy, fovx, near, far, world, world @ proj)


def read_inputs(source, split):
    model = source / "sparse/0"
    cameras = read_intrinsics_binary(str(model / "cameras.bin"))
    rows = read_extrinsics_binary(str(model / "images.bin"))
    views = {row.name: camera(row, cameras[row.camera_id]) for row in rows.values()}
    train = (split / "train.txt").read_text().splitlines()
    test = (split / "test.txt").read_text().splitlines()
    if len(train) != 1157 or len(test) != 166 or set(train) & set(test):
        raise ValueError("Unexpected train/test split")
    masks = {}
    for name in train:
        with Image.open(source / "object_mask" / name) as image:
            mask = np.asarray(image)
        if mask.shape != (views[name].image_height, views[name].image_width):
            raise ValueError(f"Wrong mask shape for {name}")
        masks[name] = torch.tensor(mask, dtype=torch.uint8)
    return views, train, test, masks


def stop(start):
    torch.cuda.synchronize()
    return time.perf_counter() - start


def votes_for(names, views, masks, gaussians, pipe, background, num_obj):
    votes = torch.zeros((num_obj + 1, len(gaussians.get_xyz)), device="cuda")
    start = time.perf_counter()
    for name in names:
        result = flashsplat_render(views[name], gaussians, pipe, background,
                                   gt_mask=masks[name].cuda(), obj_num=num_obj)
        votes.add_(result["used_count"])
    count_time = stop(start)
    start = time.perf_counter()
    winners = multi_instance_opt(votes, slackness=0.0)
    strength, labels = winners.max(dim=0)
    labels = torch.where(strength > 0, labels, -1).to(torch.int16)
    solve_time = stop(start)
    return labels, count_time, solve_time


def preview(source, views, tests, gaussians, pipe, background, labels, out):
    rng = np.random.default_rng(42)
    palette = np.vstack([[50, 50, 50], [25, 25, 25],
                         rng.integers(56, 256, (255, 3))])
    colors = torch.tensor(palette, dtype=torch.float32, device="cuda") / 255
    colors = colors[labels.long() + 1].contiguous()
    width, height = 320, 200
    ids = [tests[i] for i in (0, 55, 110, 165)]
    canvas = Image.new("RGB", (width * 3, len(ids) * (height + 21) + 24), "#171717")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for col, title in enumerate(("Held-out RGB", "Fixed map RGB", "FlashSplat label colors")):
        draw.text((col * width + 7, 4), title, font=font, fill="white")
    for row, name in enumerate(ids):
        view = views[name]
        with Image.open(source / "images" / name) as original:
            gt = original.convert("RGB")
        rgb = flashsplat_render(view, gaussians, pipe, background)["render"]
        groups = flashsplat_render(view, gaussians, pipe, background,
                                   override_color=colors)["render"]
        rgb = to_pil_image(rgb.clamp(0, 1).cpu())
        groups = to_pil_image(groups.clamp(0, 1).cpu())
        y = 24 + row * (height + 21)
        for col, image in enumerate((gt, rgb, groups)):
            canvas.paste(image.resize((width, height), Image.Resampling.LANCZOS), (col * width, y))
        draw.text((7, y + height + 1), name, font=font, fill="white")
    canvas.save(out / "comparison.jpg", quality=93)


@torch.no_grad()
def benchmark(args):
    start = time.perf_counter()
    torch.cuda.init()
    context = stop(start)
    start = time.perf_counter()
    gaussians = GaussianModel(3)
    gaussians.load_ply(str(args.ply))
    model_load = stop(start)
    start = time.perf_counter()
    views, train, tests, masks = read_inputs(args.dataset, args.split)
    input_load = stop(start)
    if args.expected_points and len(gaussians.get_xyz) != args.expected_points:
        raise ValueError("Unexpected number of input Gaussians")
    maximum = max(int(mask.max()) for mask in masks.values())
    if maximum != 255:
        raise ValueError(f"Expected E047 labels 0–255, got max {maximum}")
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False,
                           convert_SHs_python=False)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    args.output.mkdir(parents=True)
    with (args.output / "timings.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("views", "run", "vote_seconds", "solve_seconds", "total_seconds"))
        first, warm_vote, warm_solve = votes_for(train[:3], views, masks, gaussians, pipe, background, 256)
        writer.writerow((3, "warmup", warm_vote, warm_solve, warm_vote + warm_solve))
        del first
        if args.smoke:
            return

        start_e2e = time.perf_counter()
        labels, vote, solve = votes_for(train, views, masks, gaussians, pipe, background, 256)
        writer.writerow((len(train), "full", vote, solve, vote + solve))
        stream.flush()
        start = time.perf_counter()
        exported = labels.cpu().numpy()
        assigned = int(np.count_nonzero(exported >= 0))
        foreground = int(np.count_nonzero(exported > 0))
        groups = int(len(np.unique(exported[exported > 0])))
        if foreground == 0:
            raise ValueError("FlashSplat assigned no foreground Gaussians")
        np.save(args.output / "labels.npy", exported)
        label_export = stop(start)
        full_latency = stop(start_e2e)
        full_peak_gib = torch.cuda.max_memory_allocated() / 2**30
        start = time.perf_counter()
        preview(args.dataset, views, tests, gaussians, pipe, background, labels, args.output)
        preview_time = stop(start)
        medians = {}
        for n in (3, 5, 10, 20, 50):
            seconds = []
            for index, offset in enumerate((0, 400, 800), start=1):
                _, sample_vote, sample_solve = votes_for(
                    train[offset:offset+n], views, masks, gaussians, pipe, background, 256)
                total = sample_vote + sample_solve
                seconds.append(total)
                writer.writerow((n, index, sample_vote, sample_solve, total))
            medians[n] = statistics.median(seconds)

    summary = dict(
        input_views=len(train), illustrative_test_views=4, gaussians=len(exported),
        assigned=assigned, foreground=foreground, groups=groups,
        gpu=torch.cuda.get_device_name(), input_ply=str(args.ply),
        context_seconds=context, map_load_seconds=model_load, input_load_seconds=input_load,
        warmup_seconds=warm_vote + warm_solve, vote_seconds=vote, solve_seconds=solve,
        label_export_seconds=label_export, preview_seconds=preview_time,
        cached_input_label_seconds=full_latency,
        input_and_label_seconds=context + model_load + input_load + full_latency,
        small_batch_median_seconds=medians, full_peak_allocated_gib=full_peak_gib,
    )
    (args.output / "timings.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("ply", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-points", type=int, default=867056)
    parser.add_argument("--smoke", action="store_true")
    benchmark(parser.parse_args())
