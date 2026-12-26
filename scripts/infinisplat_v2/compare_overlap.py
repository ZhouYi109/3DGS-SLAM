"""Re-render the fixed-intrinsics E054 control and compare with selected views."""
import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import torch
from gsplat import rasterization
from infinisplat.pipeline import prepare_images


def device(array):
    return torch.as_tensor(array, device="cuda", dtype=torch.float32).contiguous()


def read_rows(path):
    with path.open() as stream:
        return {row["image"]: row for row in csv.DictReader(stream)}


@torch.no_grad()
def frames(args, selected, baseline):
    torch.set_num_threads(2)
    for folder in sorted(args.control.glob("submap-*")):
        with np.load(folder / "scene.npz") as scene:
            params = {name: device(scene[name]) for name in ("means", "scales", "quats")}
            params["opacities"] = device(scene["opacities"]).reshape(-1)
            params["colors"] = device(scene["sh"])
            intrinsic = np.median(scene["intrinsics"], axis=0)
        with np.load(folder / "test_cameras.npz") as cameras:
            names = cameras["image"].tolist()
            view = device(np.linalg.inv(cameras["c2w"]))
        rgb = prepare_images([args.data / "images" / name for name in names], 518, max_views=50)[0][0]
        truth = rgb.permute(0, 2, 3, 1).mul(255).round().byte().numpy()
        for start in range(0, len(names), 4):
            matrices = view[start:start + 4]
            rendered, alpha, _ = rasterization(
                **params, viewmats=matrices, Ks=device(np.repeat(intrinsic[None], len(matrices), axis=0)),
                width=518, height=322, sh_degree=0, eps2d=0.01, near_plane=0.04,
                packed=True, rasterize_mode="classic", camera_model="pinhole", render_mode="RGB",
            )
            pixels = rendered.clamp(0, 1).mul(255).round().byte().cpu().numpy()
            missing = (alpha < 0.9).float().mean((1, 2, 3)).cpu().tolist()
            for i, old in enumerate(pixels):
                name = names[start + i]
                row = selected[name]
                gt = truth[start + i]
                score = -10 * np.log10(np.mean(((old.astype(float) - gt) / 255) ** 2))
                if abs(score - float(baseline[name]["PSNR"])) > 0.01:
                    raise ValueError(f"Control failed to reproduce {name}")
                new = args.output / f"submap-{int(row['submap']):03}" / name
                canvas = Image.new("RGB", (1554, 350), "#172328")
                canvas.paste(Image.fromarray(gt), (0, 28))
                canvas.paste(Image.fromarray(old), (518, 28))
                with Image.open(new) as image:
                    canvas.paste(image, (1036, 28))
                draw = ImageDraw.Draw(canvas)
                titles = (f"RGB   {name}", f"E054   {score:.2f} dB",
                          f"E055   {args.method}   {float(row['PSNR']):.2f} dB")
                for column, label in enumerate(titles):
                    draw.text((518 * column + 8, 5), label, fill="white")
                yield name, missing[i], canvas


def main(args):
    selected = read_rows(args.output / f"{args.method}.csv")
    baseline = read_rows(args.reference)
    if selected.keys() != baseline.keys():
        raise ValueError("Held-out lists differ")
    command = [args.ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1554x350", "-r", "10", "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "6", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(args.output / "comparison.mp4")]
    coverage = {}
    montage = Image.new("RGB", (1554, 3 * 350))
    samples = ["000030.png", "000130.png", "001149.png"]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin:
            for name, missing, canvas in frames(args, selected, baseline):
                coverage[name] = missing
                process.stdin.write(canvas.tobytes())
                if name in samples:
                    montage.paste(canvas, (0, samples.index(name) * 350))
        if process.wait() or list(coverage) != sorted(selected):
            raise RuntimeError("Incomplete comparison export")
    montage.save(args.output / "paired.jpg", quality=95)
    with (args.output / "control_alpha.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "low_alpha"])
        writer.writerows(coverage.items())
    print("Matched control frames", len(coverage), "low alpha", np.mean(list(coverage.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--method", choices=("time", "pose", "coverage"), default="coverage")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    main(parser.parse_args())
