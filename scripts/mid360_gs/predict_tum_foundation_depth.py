"""Benchmark four-view geometry models with the same sparse metric scale fit."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from compare_tum_depth_completion import frames, save_json


def load_depth_predictor(method, checkpoint, omega_resolution=416):
    if method == "vggt-omega":
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images

        model = VGGTOmega()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval().to("cuda")

        @torch.inference_mode()
        def predict(paths):
            images = load_and_preprocess_images(paths, image_resolution=omega_resolution)
            depth = model(images.to("cuda"))["depth"][0, 0, ..., 0]
            return depth.float().cpu().numpy()

        return predict

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if method == "vggt":
        from models.backends import ReconstructionModel
        from models.preprocessing import prepare_images

        model = ReconstructionModel("vggt", "cuda", checkpoint).model

        @torch.inference_mode()
        def predict(paths):
            prepared = prepare_images(paths, "vggt")
            image_h, image_w = prepared.images.shape[-2:]
            if tuple(prepared.valid_bounds[0]) != (0, 0, image_w - 1, image_h - 1):
                raise ValueError("This benchmark requires an uncropped, unpadded TUM query")
            with torch.autocast("cuda", dtype=dtype):
                depth = model(prepared.images.to("cuda"))["depth"][0, 0, ..., 0]
            return depth.float().cpu().numpy()

        return predict

    from depth_anything_3.cfg import create_object
    from depth_anything_3.utils.io.input_processor import InputProcessor
    from safetensors import safe_open

    config = json.loads((checkpoint / "config.json").read_text())
    if config["model_name"] != "da3-large":
        raise ValueError(f"Expected the official DA3-LARGE checkpoint, got {config['model_name']}")
    model = create_object(config["config"])
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt", device="cpu") as weights:
        state = {name: weights.get_tensor(name) for name in weights.keys()}
        for alias, original in (weights.metadata() or {}).items():
            if original in state and alias not in state:
                state[alias] = state[original]
    model.load_state_dict({name.removeprefix("model."): value for name, value in state.items()})
    del state
    model.eval().to("cuda")
    prepare = InputProcessor()

    @torch.inference_mode()
    def predict(paths):
        images, _, _ = prepare(
            [str(path) for path in paths], process_res=518, process_res_method="upper_bound_resize",
            num_workers=4,
        )
        with torch.autocast("cuda", dtype=dtype):
            depth = model(images[None].to("cuda"), export_feat_layers=[])["depth"][0, 0]
        return depth.squeeze(-1).float().cpu().numpy()

    return predict


def scale_depth(depth, anchors):
    if depth.ndim != 2:
        raise ValueError(f"Expected a 2D depth map, got {depth.shape}")
    native = Image.fromarray(depth)
    target_size = (anchors.shape[1], anchors.shape[0])
    depth = np.asarray(native.resize(target_size, Image.Resampling.BILINEAR))
    valid = np.isfinite(depth) & (depth > 0)
    used = valid & np.isfinite(anchors) & (anchors > 0)
    if used.sum() < 3:
        raise ValueError("Too few valid projected anchors to fit a metric scale")
    scale = float(np.median(anchors[used].astype(np.float64) / depth[used]))
    return np.where(valid, depth * scale, 0).astype(np.float32), scale, int(used.sum())


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("method", choices=("vggt", "vggt-omega", "da3"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--omega-resolution", choices=(416, 512), type=int, default=416)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    source = json.loads((args.inputs / "inputs.json").read_text())
    if [row["frame"] for row in source["frames"]] != frames(args.data, "test"):
        raise ValueError("Frozen inputs differ from the E226 test list")
    training = set(frames(args.data, "train"))
    args.output.mkdir(parents=True, exist_ok=False)
    tick = perf_counter()
    predictor = load_depth_predictor(args.method, args.checkpoint, args.omega_resolution)
    torch.cuda.synchronize()
    model_load_s = perf_counter() - tick
    inference_s, fit_write_s = 0., 0.
    diagnostics = []
    for row in source["frames"][:args.limit]:
        frame = row["frame"]
        context = row["sources"][:3]
        if len(context) != 3 or not set(context) <= training:
            raise ValueError(f"{frame}: expected exactly three training context views")
        tick = perf_counter()
        native = predictor([args.data / "images" / name for name in (frame, *context)])
        inference_s += perf_counter() - tick
        tick = perf_counter()
        anchors = np.load(args.inputs / f"{frame}.npy")
        metric, scale, used = scale_depth(native, anchors)
        np.save(args.output / f"{frame}.npy", metric)
        fit_write_s += perf_counter() - tick
        diagnostics.append(dict(frame=frame, context=context, native_hw=list(native.shape),
                                scale=scale, anchors_used=used))
        print(f"{args.method} {len(diagnostics)}/{len(source['frames'][:args.limit])} {frame} "
              f"{native.shape} scale={scale:.6f} anchors={used}", flush=True)
    save_json(args.output / "diagnostics.json", diagnostics)
    save_json(args.output / "timing.json", dict(
        frames=len(diagnostics), model_load_s=model_load_s, inference_s=inference_s,
        fit_and_write_s=fit_write_s, wall_s=perf_counter() - started,
    ))


if __name__ == "__main__":
    main()
