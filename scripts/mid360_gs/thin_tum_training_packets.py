"""Create a nested, lower-density copy of the frozen E226 training packets."""

import argparse
import json
import struct
from pathlib import Path
from time import perf_counter

import numpy as np


def thin(source, output, fraction, seed):
    started = perf_counter()
    source = source.resolve()
    train = (source / "train.txt").read_text().splitlines()
    test = (source / "test.txt").read_text().splitlines()
    if len(set(train)) != len(train) or set(train) & set(test):
        raise ValueError("Expected disjoint training and test frame lists")

    packets = output / "training_packets"
    packets.mkdir(parents=True)
    for name in ("images", "manifest.csv", "protocol.json", "test_depth", "train.txt", "test.txt"):
        (output / name).symlink_to(source / name)
    cameras = output / "sparse/0"
    cameras.mkdir(parents=True)
    for name in ("cameras.bin", "images.bin"):
        (cameras / name).symlink_to(source / "sparse/0" / name)
    native = output / "native"
    native.mkdir()
    (native / "fast").symlink_to("../training_packets")
    (native / "frames.txt").symlink_to("../train.txt")
    (native / "images").symlink_to("../images")
    (native / "intrinsics.txt").symlink_to(source / "native/intrinsics.txt")

    rng = np.random.default_rng(seed)
    header = struct.Struct("<8di")
    rows = []
    for name in train:
        packet_name = f"{name}.bin"
        with (source / "training_packets" / packet_name).open("rb") as stream:
            *pose, count = header.unpack(stream.read(header.size))
            points = np.frombuffer(stream.read(), dtype="<f4").reshape(count, 9)
        if count < 1:
            raise ValueError(f"No depth samples in {packet_name}")
        retained = max(1, int(count * fraction))
        indices = np.sort(rng.choice(count, retained, replace=False))
        with (packets / packet_name).open("wb") as stream:
            stream.write(header.pack(*pose, retained))
            points[indices].tofile(stream)
        rows.append(dict(frame=name, original=count, retained=retained))

    summary = dict(
        keep_fraction=fraction,
        seed=seed,
        original_points=sum(row["original"] for row in rows),
        retained_points=sum(row["retained"] for row in rows),
        wall_s=perf_counter() - started,
        frames=rows,
    )
    (output / "sampling.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep-fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if not 0 < args.keep_fraction < 1:
        parser.error("--keep-fraction must be between 0 and 1")
    thin(args.source, args.output, args.keep_fraction, args.seed)
