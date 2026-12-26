"""Verify matching RGB targets and measure PSNR of saved renders."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path, help="remotecode-bit archive")
parser.add_argument("run_id", help="run folder under each project's runs/")
args = parser.parse_args()
root = args.root
data = root / "datasets/mid360/E036"
out = data.parent / args.run_id
out.mkdir(exist_ok=True)
names = (data / "frames.txt").read_text().splitlines()
lm = root / "lightning-lm/runs" / args.run_id / "map"
lic = root / "Gaussian-LIC2/runs" / args.run_id / "map"
instant = root / "InstantGS-repro/runs" / args.run_id / "test/ours_1000"
labels = ["Reference", "Lightning-LM", "Gaussian-LIC2", "InstantGS"]

def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32)

frames = []
columns = []
for i in range(0, len(names), 8):
    target = read_rgb(data / "images" / names[i])
    instant_name = f"{i // 8:05d}.png"
    native_name = f"test_{i:04d}.jpg"
    reference_instant = read_rgb(instant / "gt" / instant_name)
    assert np.max(np.abs(target - reference_instant)) <= 1, names[i]
    for project in (lm, lic):
        reference_jpg = read_rgb(project / "gt" / native_name)
        assert np.mean(np.abs(target - reference_jpg)) < 6, (project, names[i])
    renders = [read_rgb(lm / "render" / native_name),
               read_rgb(lic / "render" / native_name),
               read_rgb(instant / "renders" / instant_name)]
    assert all(p.shape == target.shape for p in renders)
    frames.append([names[i], *[float(10 * np.log10(255**2 / np.mean((p - target)**2))) for p in renders]])
    if i // 8 in (4, 21, 34):
        columns.append((names[i], [target, *renders]))

with (out / "common_psnr.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["image", *labels[1:]])
    writer.writerows(frames)
scores = dict(zip(labels[1:], np.mean([v[1:] for v in frames], axis=0)))
summary = {"common_frames": len(frames), "mean_psnr_db": scores}
(out / "common_psnr.json").write_text(json.dumps(summary, indent=2))
print(summary)

w, h, top, left = 320, 200, 32, 112
sheet = Image.new("RGB", (left + len(columns) * w, top + h * len(labels)), "#f1f4f8")
draw = ImageDraw.Draw(sheet)
for j, name in enumerate(labels):
    draw.text((8, top + j * h + h // 2 - 6), name, fill="#152030")
for k, (name, views) in enumerate(columns):
    draw.text((left + k * w + 8, 9), name, fill="#152030")
    for j, arr in enumerate(views):
        image = Image.fromarray(arr.astype(np.uint8)).resize((w, h), Image.Resampling.LANCZOS)
        sheet.paste(image, (left + k * w, top + j * h))
sheet.save(out / "renders.jpg", quality=92)
