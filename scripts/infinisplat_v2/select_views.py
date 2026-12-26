"""Compare submap selectors on identical InfiniSplat candidate renders."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from run import write_json


def view_cost(anchors, target):
    # Angular and translation distances are measured within each local camera gauge.
    vectors = anchors[:, :3, 3]
    baseline = np.linalg.norm(np.diff(vectors, axis=0), axis=1).mean()
    distance = np.linalg.norm(vectors - target[:3, 3], axis=1)
    angles = Rotation.from_matrix(anchors[:, :3, :3].transpose(0, 2, 1) @ target[:3, :3]).magnitude()
    return float(np.sort(angles + 0.04 * distance / max(baseline, 1e-5))[:2].mean())


def candidates(root, protocol):
    result = defaultdict(list)
    for group in protocol["submaps"]:
        directory = root / f"submap-{group['submap']:03}"
        center = np.mean([int(Path(name).stem) for name in group["keys"]])
        with np.load(directory / "scene.npz") as scene:
            anchors = scene["c2w"]
        with np.load(directory / "test_cameras.npz") as cameras:
            targets = dict(zip(cameras["image"], cameras["c2w"], strict=True))
        metrics = json.loads((directory / "metrics.json").read_text())
        for row in metrics["rows"]:
            name = row["image"]
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
            row["outside"] = not group["keys"][0] <= name <= group["keys"][-1]
            row["offset"] = abs(int(Path(name).stem) - center)
            row["pose_cost"] = view_cost(anchors, targets[name])
            result[name].append(row)
    return result


def choose(rows, method):
    if method == "time":
        return min(rows, key=lambda row: row["offset"])
    if method == "pose":
        return min(rows, key=lambda row: row["pose_cost"])
    return min(rows, key=lambda row: row["low_alpha"] + 0.12 * row["pose_cost"]
               + 0.012 * row["outside"] + 0.03 * row["fallback"])


def save_comparison(root, selected, data):
    names = ["000030.png", "000130.png", "000212.png", "001149.png"]
    width, height = 518, 322
    result = Image.new("RGB", (width * 3, (height + 28) * len(names)), "#162024")
    draw = ImageDraw.Draw(result)
    for i, name in enumerate(names):
        y = i * (height + 28)
        with Image.open(data / "images" / name) as original:
            scale = max(width / original.width, height / original.height)
            dx = max(0.0, (original.width - width / scale) / 2)
            dy = max(0.0, (original.height - height / scale) / 2)
            image = original.resize((width, height), Image.Resampling.BICUBIC,
                                    box=(dx, dy, original.width - dx, original.height - dy))
            result.paste(image, (0, y + 28))
        draw.text((8, y + 5), name + " / reference", fill="white")
        for j, mode in enumerate(("time", "coverage"), start=1):
            row = selected[mode][name]
            with Image.open(root / f"submap-{row['submap']:03}" / name) as image:
                result.paste(image, (j * width, y + 28))
            draw.text((j * width + 8, y + 5),
                      f"{mode}  {row['PSNR']:.2f} dB   /   map {row['submap']}", fill="white")
    result.save(root / "comparison.jpg", quality=95)


def main(args):
    start = perf_counter()
    root = args.output
    protocol = json.loads((root / "protocol.json").read_text())
    if not protocol.get("candidates"):
        raise ValueError("This comparison needs --candidates")
    options = candidates(root, protocol)
    names = sorted(set((args.data / "frames.txt").read_text().splitlines()) - set(protocol["keyframes"]))
    if sorted(options) != names:
        raise ValueError("Candidate renders do not cover exactly the held-out views")
    results = {}
    selected = {}
    for method in ("time", "pose", "coverage"):
        rows = [choose(options[name], method) for name in names]
        selected[method] = {row["image"]: row for row in rows}
        with (root / f"{method}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        results[method] = {key: float(np.mean([row[key] for row in rows]))
                           for key in ("PSNR", "SSIM", "LPIPS", "low_alpha")}
        results[method].update(outside=sum(row["outside"] for row in rows),
                               fallback=sum(row["fallback"] for row in rows),
                               tests=len(rows))
    results.update(selection_s=perf_counter() - start, candidates=sum(map(len, options.values())))
    write_json(root / "selected.json", results)
    print(json.dumps(results))
    save_comparison(root, selected, args.data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", type=Path)
    main(parser.parse_args())
