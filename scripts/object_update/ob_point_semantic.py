"""Run official point-based ScanNet-20 checkpoints on one annotated 3D scan."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import point_transformer_v3 as ptv3
from point_transformer_v3.weights import sha256_of


@torch.inference_mode()
def main(sample, model_name, weights, output, threads):
    torch.set_num_threads(threads)
    with np.load(sample) as stored:
        data = {key: stored[key] for key in ("coord", "color", "normal", "segment20")}
    source = ptv3.PRESETS[model_name].weights
    if sha256_of(weights) != source.sha256:
        raise ValueError(f"Unrecognized checkpoint for {model_name}")
    start = perf_counter()
    model = ptv3.load(model_name, weights=weights, head="scannet20", device="cpu")
    load_s = perf_counter() - start
    start = perf_counter()
    labels = model.predict(data["coord"], data["color"], data["normal"]).argmax(1).numpy()
    inference_s = perf_counter() - start
    truth = data["segment20"].reshape(-1).astype(np.int64)
    names = ptv3.PRESETS[model_name].heads["scannet20"].class_names
    n_classes = len(names)
    if truth.shape != labels.shape or not np.isin(labels, np.arange(n_classes)).all():
        raise ValueError("Expected one valid prediction per input point")
    valid = (truth >= 0) & (truth < n_classes)
    confusion = np.bincount(truth[valid] * n_classes + labels[valid],
                            minlength=n_classes**2).reshape(n_classes, n_classes)
    match = confusion.diagonal()
    support = confusion.sum(1)
    union = confusion.sum(0) + support - match
    seen = support > 0
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "predictions.npz", label=labels.astype("uint8"), confusion=confusion)
    summary = dict(method=model_name, points=len(labels), annotated=int(valid.sum()),
                   classes=int(seen.sum()), miou=float((match[seen] / union[seen]).mean()),
                   accuracy=float(match.sum() / confusion.sum()), loading_s=load_s,
                   inference_s=inference_s, per_class={
                       name: dict(iou=float(match[i] / union[i]), count=int(support[i]))
                       for i, name in enumerate(names) if seen[i]})
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("model_name", choices=("ptv3_scannet", "sonata"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    main(**vars(parser.parse_args()))
