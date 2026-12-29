"""Run official SPNet on the sparse RGB-D packets used by Gaussian-LIC2."""

import argparse
import json
import struct
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image


def sparse_depth(path, shape):
    with path.open("rb") as stream:
        *_, count = struct.unpack("<8di", stream.read(68))
        points = np.frombuffer(stream.read(), dtype="<f4").reshape(count, 9)
    u, v = points[:, 6:8].astype(np.intp).T
    depth = np.zeros(shape, dtype=np.float32)
    depth[v, u] = points[:, 8]
    return depth


@torch.inference_mode()
def predict(data, weights, output, stride=1):
    from SPNet.src.networks import V2Net

    started = perf_counter()
    train = (data / "train.txt").read_text().splitlines()
    test = (data / "test.txt").read_text().splitlines()
    if not train or len(set(train)) != len(train) or set(train) & set(test):
        raise ValueError("Invalid training split")
    net = V2Net([192, 384, 768, 1536], [3, 3, 27, 3], .2, "CNX")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["network"])
    net = net.cuda().eval()
    output.mkdir(parents=True, exist_ok=False)
    stats = []
    selected = list(enumerate(train))[::stride]
    for index, name in selected:
        with Image.open(data / "images" / name) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        depth = sparse_depth(data / "training_packets" / (name + ".bin"), rgb.shape[:2])
        rgb_t = torch.from_numpy(rgb).to("cuda").permute(2, 0, 1)[None] / 255.
        depth_t = torch.from_numpy(depth).to("cuda")[None, None] / 200.
        height, width = depth.shape
        if height % 32 or width % 32:
            padding = (0, (-width) % 32, 0, (-height) % 32)
            rgb_t = torch.nn.functional.pad(rgb_t, padding, mode="replicate")
            depth_t = torch.nn.functional.pad(depth_t, padding)
        prediction = (net(rgb_t, depth_t, (depth_t > 0).float())[0, 0, :height, :width] * 200.).cpu().numpy()
        if prediction.shape != depth.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid SPNet depth for {name}")
        observed = depth > 0
        if not observed.any():
            raise ValueError(f"No measured depth anchors in {name}")
        residual = prediction[observed] - depth[observed]
        prediction.astype("<f4", copy=False).tofile(output / f"{index:04d}.f32")
        stats.append(dict(frame=name, anchors=int(observed.sum()),
                          mean_signed_m=float(residual.mean()), mae_m=float(np.abs(residual).mean())))
        if len(stats) % 50 == 0 or len(stats) == len(selected):
            print(f"SPNet {len(stats)}/{len(selected)}", flush=True)
    (output / "summary.json").write_text(json.dumps(dict(frames=stats, wall_s=perf_counter() - started)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("spnet_source", type=Path, help="Directory containing the official SPNet package")
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=1, help="Predict every Nth training frame")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    sys.path.insert(0, str(args.spnet_source))
    predict(args.data, args.weights, args.output, args.stride)
