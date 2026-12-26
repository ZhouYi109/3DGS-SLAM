"""Check Gaussian Grouping's held-out RGB and instance-mask renders."""
import csv
import json
import sys
from pathlib import Path

import lpips
import numpy as np
from PIL import Image
from plyfile import PlyData
import torch
from utils.loss_utils import ssim


def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def score(dataset, output, steps):
    test = output / "test" / f"ours_{steps}"
    train_names = {p.stem for p in (dataset / "images_train").iterdir() if p.is_file()}
    test_names = sorted(p for p in (dataset / "images").iterdir()
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                        and p.stem not in train_names)
    renders = sorted((test / "renders").glob("*.png"))
    if not renders or len(renders) != len(test_names):
        raise ValueError("Render count does not match the official held-out split")

    model = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    scores = []
    for path, original in zip(renders, test_names, strict=True):
        pred = rgb(path)
        target = rgb(test / "gt" / path.name)
        mask = rgb(test / "objects_pred" / path.name)
        if not np.array_equal(target, rgb(original)) or pred.shape != mask.shape:
            raise ValueError(f"Render and reference do not match for {original.name}")
        groups = len(np.unique(mask.reshape(-1, 3), axis=0))
        pred_rgb, target_rgb = (x.astype(np.float32) / 255 for x in (pred, target))
        mse = np.mean((pred_rgb - target_rgb) ** 2)
        psnr = -10 * np.log10(mse)
        inputs = [torch.from_numpy(x).permute(2, 0, 1)[None].cuda()
                  for x in (pred_rgb, target_rgb)]
        with torch.inference_mode():
            similarity = ssim(*inputs).item()
            distance = model(*inputs, normalize=True).item()
        scores.append((original.name, float(psnr), similarity, distance, groups))

    saved = output / "point_cloud" / f"iteration_{steps}"
    vertices = PlyData.read(saved / "point_cloud.ply")["vertex"]
    features = [name for name in vertices.data.dtype.names if name.startswith("obj_dc_")]
    if len(features) != 16 or not (saved / "classifier.pth").is_file():
        raise ValueError("Export does not contain the identity features and classifier")

    fields = ("image", "psnr", "ssim", "lpips", "mask_colors")
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(scores)
    summary = dict(train_frames=len(train_names), test_frames=len(scores), steps=steps,
                   gaussians=vertices.count, identity_dimensions=len(features),
                   single_label_frames=sum(row[-1] < 2 for row in scores))
    summary.update(zip(fields[1:4], np.asarray([row[1:4] for row in scores]).mean(0)))
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    score(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
