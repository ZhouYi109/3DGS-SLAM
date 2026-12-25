"""Verify and aggregate unmodified InstantGS full_eval runs. Python 3.10+, standard library."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

# Image counts in the three benchmark archives used by the authors.
SETS = {
    "Mip-NeRF360": dict(bicycle=194, flowers=173, garden=185, stump=125, treehill=141,
                        room=311, counter=240, kitchen=279, bonsai=292),
    "Tanks&Temples": dict(truck=251, train=301),
    "Deep Blending": dict(drjohnson=263, playroom=225),
}
KEYS = ("train_time_sec", "PSNR", "SSIM", "LPIPS", "test_fps", "gaussian_number")
# Table 1, https://arxiv.org/html/2612.29510v1 ; last column in millions.
PAPER = {
    "default": [(0.60,27.32,.822,.217,6765,1.5), (.53,23.58,.857,.172,6810,.8),
                (.31,30.22,.910,.252,11214,.8)],
    "quality": [(2.41,28.17,.834,.195,3683,3.3), (1.91,24.66,.874,.146,3671,1.8),
                (1.07,30.45,.914,.233,7567,1.6)],
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder, scene, count, iterations, files):
    method = f"ours_{iterations}"
    cfg = read(folder / "config.json")
    images = "images"
    if scene in SETS["Mip-NeRF360"]:
        images = "images_2" if scene in ("room", "kitchen", "counter", "bonsai") else "images_4"
    if not (cfg["eval"] and cfg["images"] == images and cfg["iterations"] == iterations
            and Path(cfg["source_path"]).name == scene and not cfg["metrics_only"]):
        raise ValueError(f"{folder}: expected official evaluation settings")
    result = read(folder / "results.json")[method]
    if not all(math.isfinite(result[k]) and result[k] > 0 for k in (*KEYS, "peak_memory_bytes")):
        raise ValueError(f"{folder}: missing or invalid metric")
    per_view = read(folder / "per_view.json")[method]
    expected = {f"{i:05d}.png" for i in range((count + 7) // 8)}
    for metric in ("PSNR", "SSIM", "LPIPS"):
        scores = per_view[metric]
        if set(scores) != expected or not math.isclose(fmean(scores.values()), result[metric], abs_tol=1e-5):
            raise ValueError(f"{folder}: inconsistent per-view {metric}")
    if files:
        ply = folder / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
        with ply.open("rb") as stream:
            header = stream.read(4096).split(b"end_header")[0].splitlines()
        if f"element vertex {result['gaussian_number']}".encode() not in header:
            raise ValueError(f"{folder}: PLY vertex count mismatch")
        for name in ("gt", "renders"):
            paths = (folder / "test" / method / name).glob("*.png")
            if {p.name for p in paths if p.stat().st_size} != expected:
                raise ValueError(f"{folder}: incomplete {name}")
    return dict(result, views=len(expected))


def collect(root, files):
    report = {}
    for mode, subdir, iterations in [("default", "eval", 1000), ("quality", "eval_quality", 1600)]:
        report[mode] = {}
        for (dataset, scenes), ref in zip(SETS.items(), PAPER[mode]):
            rows = {s: verify(root / subdir / s, s, n, iterations, files) for s, n in scenes.items()}
            avg = {k: fmean(row[k] for row in rows.values()) for k in KEYS}
            paper = dict(zip(KEYS, ref))
            paper["gaussian_number"] *= 1e6
            report[mode][dataset] = dict(measured=avg, paper=paper, scenes=rows,
                                          time_ratio=avg["train_time_sec"]/paper["train_time_sec"],
                                          psnr_delta=avg["PSNR"]-paper["PSNR"])
            print(mode, dataset, " ".join(f"{k}={v:.5f}" for k, v in avg.items()))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="parent of eval and eval_quality")
    p.add_argument("--check-files", action="store_true", help="also check PLY headers and PNG inventories")
    args = p.parse_args()
    data = collect(args.root, args.check_files)
    (args.root / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
