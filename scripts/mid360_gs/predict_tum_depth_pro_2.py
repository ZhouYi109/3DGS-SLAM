"""Export Depth Pro 2 metric predictions for the fixed TUM holdout."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from compare_tum_depth_completion import frames, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    started = perf_counter()
    import numpy as np
    from PIL import Image
    from safetensors.torch import load_file
    import torch
    from depth_pro_2 import DepthPro2
    from depth_pro_2.model import to_normalized_tensor

    inputs = json.loads((args.inputs / "inputs.json").read_text())
    test = frames(args.data, "test")
    if [row["frame"] for row in inputs["frames"]] != test:
        raise ValueError("Calibration metadata differs from the fixed TUM holdout")
    focal_px = float(inputs["intrinsics"][0][0])
    if not np.isfinite(focal_px) or focal_px <= 0:
        raise ValueError("Depth Pro 2 requires a positive calibrated focal length")

    device = torch.device("cuda")
    config = json.loads((args.weights / "config.json").read_text())
    if config["fov"]:
        raise ValueError("Expected the depth-only checkpoint for known focal length")
    with torch.device(device):
        model = DepthPro2(**config, precision=torch.bfloat16)
    model.load_state_dict(load_file(args.weights / "depthpro2-l.safetensors"), strict=True)
    model.eval()
    torch.cuda.synchronize()
    load_s = perf_counter() - started

    args.output.mkdir(parents=True, exist_ok=False)
    times = []
    with torch.inference_mode():
        for index, frame in enumerate(test, 1):
            tick = perf_counter()
            with Image.open(args.data / "images" / frame) as image:
                rgb = np.array(image.convert("RGB"))
            prediction = model.infer(to_normalized_tensor(rgb, device), f_px=focal_px)
            depth = prediction["depth"].float().cpu().numpy()
            if depth.shape != rgb.shape[:2]:
                raise ValueError(f"Expected registered image dimensions for {frame}")
            np.save(args.output / f"{frame}.npy", depth)
            times.append(perf_counter() - tick)
            if index % 12 == 0 or index == len(test):
                print(f"Depth Pro 2 {index}/{len(test)}", flush=True)
    save_json(args.output / "timing.json", dict(
        frames=len(test), focal_px=focal_px, model_load_s=load_s,
        prediction_and_export_s=sum(times), wall_s=perf_counter() - started,
        per_frame_s=times,
    ))


if __name__ == "__main__":
    main()
