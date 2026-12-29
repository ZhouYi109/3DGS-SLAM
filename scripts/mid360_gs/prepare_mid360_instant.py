"""Build FAST-LIVO2 InstantGS seeds from the E291 training packets only."""
import argparse
import json
from pathlib import Path

import numpy as np
from prepare_tum_surface_seed import prepare, prepare_measured, store_ply
from utils.colmap import read_extrinsics_binary


VOXEL_M = .05  # MID360 E038 spacing, identical in both branches


def build(source, cameras, data):
    split = json.loads((source / "protocol.json").read_text())
    split["depth_range"] = split["depth_range_m"]
    train, test = [(source / f"{part}.txt").read_text().splitlines() for part in ("train", "test")]
    src = cameras / "sparse/0"
    names = sorted(v.name for v in read_extrinsics_binary(str(src / "images_fast.bin")).values())
    if (len(train), len(test)) != (1157, 166) or names[::8] != test or sorted(set(names)-set(test)) != train:
        raise ValueError("FAST-LIVO2 camera split mismatch")
    data.mkdir()
    for key in ("train.txt", "test.txt", "images", "training_packets"):
        (data / key).symlink_to((source / key).resolve())
    sparse = data / "sparse/0"
    sparse.mkdir(parents=True)
    (sparse / "images.bin").symlink_to((src / "images_fast.bin").resolve())
    (sparse / "cameras.bin").symlink_to((src / "cameras.bin").resolve())
    cloud = np.concatenate([np.fromfile(source / "training_packets" / (name + ".bin"),
                                        "<f4", offset=68).reshape(-1, 9)[:, :6] for name in train])
    if len(cloud) != split["projected_train_rays"] or not np.isfinite(cloud).all():
        raise ValueError("Invalid training cloud")
    _, keep = np.unique(np.floor(cloud[:, :3] / VOXEL_M).astype(np.int32), axis=0, return_index=True)
    store_ply(sparse / "points3D.ply", cloud[keep, :3], cloud[keep, 3:].astype(np.uint8))
    split.update(voxel_m=VOXEL_M, measured_seeds=len(keep))
    (data / "protocol.json").write_text(json.dumps(split, indent=2))
    print(split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--build", nargs=2, type=Path, metavar=("PACKETS", "CAMERAS"))
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.build:
        build(*args.build, args.data)
    elif args.seed and args.predictions:
        prepare(args.data, args.predictions, args.seed, voxel_m=VOXEL_M)
    elif args.seed:
        prepare_measured(args.data, args.seed)
    else:
        parser.error("Specify --build or --seed")
