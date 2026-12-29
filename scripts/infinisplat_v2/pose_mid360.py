"""Infer anchor poses on the exact RGB frames registered by MID360 COLMAP."""

import argparse
import csv
import json
import time
import zlib
from pathlib import Path

import torch
from infinisplat.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="E038 rectified RGB directory")
    parser.add_argument("frames", type=Path, help="E035 frames.csv")
    parser.add_argument("timestamps", type=Path, help="E035 global_poses/camera_m.tum")
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--views", type=int, choices=(4, 8), default=4)
    parser.add_argument("--overlap", type=int, default=2)
    args = parser.parse_args()
    if not 2 <= args.overlap < args.views:
        parser.error("Overlap must be at least two and smaller than the view count")
    start = time.perf_counter()
    available = set((args.data / "frames.txt").read_text().splitlines())
    registered = [float(row.split()[0]) for row in args.timestamps.read_text().splitlines()]
    with args.frames.open(newline="") as stream:
        stamps = {
            row["file"]: int(row["stamp_ns"])
            for row in csv.DictReader(stream)
            if row["file"] in available
            and any(abs(int(row["stamp_ns"]) * 1e-9 - stamp) < 1e-6 for stamp in registered)
        }
    names = list(stamps)
    if len(names) != 331:
        raise ValueError(f"Expected 331 E035 frames inside E038, got {len(names)}")
    # The E035 list is already sampled every fourth capture; keep all selected names.
    view_count, overlap = args.views, args.overlap
    last = len(names) - view_count
    starts = list(range(0, last + 1, view_count - overlap))
    if starts[-1] != last:
        starts.append(last)
    groups = [names[index:index + view_count] for index in starts]
    pipeline = Pipeline.from_pretrained(args.weights)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - start
    windows = []
    for index, group in enumerate(groups):
        tic = time.perf_counter()
        with torch.inference_mode():
            result = pipeline.reconstruct(
                [args.data / "images" / name for name in group],
                pose_mode="da3-pose", long_side=518, max_views=view_count, refinement_steps=0,
            )
            poses = result["c2w"].cpu().numpy()
        if poses.shape != (view_count, 4, 4) or not torch.isfinite(result["c2w"]).all().item():
            raise ValueError(f"Invalid camera poses for submap {index}")
        del result
        windows.append({"frames": group, "c2w": poses.tolist(), "elapsed_s": time.perf_counter() - tic})
        if (index + 1) % 25 == 0:
            print(f"{index + 1}/{len(groups)}", flush=True)
    payload = {
        "source": "InfiniSplat v2 da3-pose, E035 RGB frame IDs, E038 rectification",
        "stamps_ns": stamps, "windows": windows, "views": view_count, "overlap": overlap,
        "setup_s": setup_s, "through_inference_s": time.perf_counter() - start,
    }
    compressed = zlib.compress(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_bytes(compressed)
    temporary.replace(args.output)
    print(f"Saved {len(windows)} windows, wall {time.perf_counter() - start:.3f} s", flush=True)


if __name__ == "__main__":
    main()
