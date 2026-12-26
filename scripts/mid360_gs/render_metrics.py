"""Measure PSNR, SSIM and VGG LPIPS against the common PNG test images."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics

data, out, step = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
names = (data / "test.txt").read_text().splitlines()
folder = out / "test" / f"ours_{step}"
renders = sorted((folder / "renders").glob("*.png"))
assert len(renders) == len(names)

def read(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))

def pair(index):
    target = read(data / "images" / names[index])
    rendered = read(renders[index])
    saved_gt = read(folder / "gt" / renders[index].name)
    assert target.shape == rendered.shape == saved_gt.shape
    assert np.abs(target.astype("i2") - saved_gt).max() <= 1, names[index]
    return tuple(torch.from_numpy(a).permute(2,0,1).cuda() for a in (rendered, target))

metrics = ImageMetrics(LPIPS().cuda().eval())
metrics.add(pair(i) for i in range(len(names)))
vectors = metrics.per_view_scores()
with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["image", *vectors])
    writer.writerows(zip(names, *(v.tolist() for v in vectors.values()), strict=True))
summary = {"frames": len(names), **{key: float(v.mean()) for key, v in vectors.items()}}
(out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
