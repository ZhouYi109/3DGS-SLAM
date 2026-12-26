"""Prepare the Gaussian Grouping scene from the fixed E038 split."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def scene_names(source, split):
    return (source / f"{split}.txt").read_text().splitlines()


def link(source, scene):
    train = scene_names(source, "train")
    test = scene_names(source, "test")
    if (len(train), len(test), len(set(train + test))) != (1157, 166, 1323):
        raise ValueError("Unexpected E038 split")
    scene.mkdir(parents=True, exist_ok=True)
    model = scene / "sparse" / "0"
    model.mkdir(parents=True, exist_ok=True)
    seed = source.parents[2] / "FastGS" / "data" / "E038" / "sparse" / "0"
    inputs = [(scene / "images", source / "images"),
              (model / "cameras.bin", source / "sparse/0/cameras.bin"),
              (model / "images.bin", source / "sparse/0/images.bin"),
              (model / "points3D.ply", seed / "points3D.ply")]
    (scene / "images_train").mkdir(exist_ok=True)
    inputs.extend((scene / "images_train" / name, source / "images" / name)
                  for name in train)
    for target, original in inputs:
        if not original.exists():
            raise FileNotFoundError(original)
        if not target.exists():
            target.symlink_to(original)
        if target.resolve() != original.resolve():
            raise ValueError(f"Unexpected target for {target}")


def deva_ids(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint32)
    return pixels[..., 0] | (pixels[..., 1] << 8) | (pixels[..., 2] << 16)


def masks(source, scene, annotations):
    train = scene_names(source, "train")
    test = scene_names(source, "test")
    counts = Counter()
    blank_masks = 0
    for name in train:
        packed = deva_ids(annotations / name)
        if packed.shape != (400, 640):
            raise ValueError(f"Unexpected mask size for {name}: {packed.shape}")
        ids, freq = np.unique(packed, return_counts=True)
        blank_masks += int(ids.size == 1 and ids[0] == 0)
        counts.update(dict(zip(ids.tolist(), freq.tolist(), strict=True)))
    background = counts.pop(0, 0)
    if not counts:
        raise ValueError("No tracked foreground masks")
    kept = sorted(counts, key=lambda i: (-counts[i], i))[:255]
    lookup = np.zeros(1 << 24, dtype=np.uint8)
    lookup[kept] = np.arange(1, len(kept) + 1, dtype=np.uint8)
    output = scene / "object_mask"
    output.mkdir(exist_ok=True)
    for name in train:
        Image.fromarray(lookup[deva_ids(annotations / name)]).save(output / name)
    # The stock renderer expects a reference file for every evaluation camera.
    # The unknown labels on held-out frames are placeholders used only for display.
    blank = Image.new("L", (640, 400))
    for name in test:
        blank.save(output / name)
    report = dict(train_frames=len(train), test_frames=len(test),
                  tracked_ids=len(counts), retained_ids=len(kept),
                  blank_training_masks=blank_masks,
                  foreground_fraction=counts.total() / (background + counts.total()),
                  retained_foreground_fraction=sum(counts[i] for i in kept) / counts.total(),
                  id_to_training_label=dict(zip(kept, range(1, len(kept) + 1), strict=True)))
    (scene / "masks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    mode, source, scene, *extra = sys.argv[1:]
    if mode == "link":
        link(Path(source), Path(scene))
    else:
        masks(Path(source), Path(scene), Path(extra[0]))
