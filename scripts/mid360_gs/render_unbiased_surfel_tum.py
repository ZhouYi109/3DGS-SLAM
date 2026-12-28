"""Validate the E226 split and export native 2D surfel predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
import torch

from arguments import ModelParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary


def validate_split(data):
    registered = read_extrinsics_binary(data / "sparse/0/images.bin")
    frames = sorted(camera.name for camera in registered.values())
    train = (data / "train.txt").read_text().splitlines()
    test = (data / "test.txt").read_text().splitlines()
    if test != frames[::8] or train != [frame for i, frame in enumerate(frames) if i % 8]:
        raise ValueError("The upstream COLMAP split must match the frozen E226 lists")
    camera, = read_intrinsics_binary(data / "sparse/0/cameras.bin").values()
    if camera.model != "PINHOLE" or not np.allclose(
        camera.params[2:], [camera.width / 2, camera.height / 2]
    ):
        raise ValueError("Unbiased Surfel's native camera requires a centered pinhole")
    if not (data / "sparse/0/points3D.ply").is_file():
        raise FileNotFoundError("Missing frozen training RGB-D initialization")
    print(f"Verified {len(train)} training frames and {len(test)} held-out frames", flush=True)
    return train, test


def stage_input(data, destination):
    sparse = Path("sparse/0")
    (destination / sparse).mkdir(parents=True, exist_ok=False)
    for name in ("images", "train.txt", "test.txt", sparse / "images.bin", sparse / "cameras.bin"):
        (destination / name).symlink_to((data / name).resolve(strict=True))

    vertices = PlyData.read(data / sparse / "points3D.ply")["vertex"].data
    normal_fields = [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    seed = np.zeros(len(vertices), dtype=vertices.dtype.descr + normal_fields)
    for field in vertices.dtype.names:
        seed[field] = vertices[field]
    PlyData([PlyElement.describe(seed, "vertex")]).write(destination / sparse / "points3D.ply")
    print(f"Staged {len(seed)} original seed positions and colors", flush=True)


@torch.inference_mode()
def render_test(dataset, pipeline, iteration, output, expected_frames, depth_key):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    cameras = scene.getTestCameras()
    if [f"{camera.image_name}.png" for camera in cameras] != expected_frames:
        raise ValueError("The loaded camera list differs from the frozen test split")
    output.mkdir(parents=True, exist_ok=False)
    background = torch.zeros(3, device="cuda")
    for camera in cameras:
        prediction = render(camera, gaussians, pipeline, background)
        rgb = (255 * prediction["render"].clamp(0, 1)).round().byte()
        np.savez(
            output / f"{camera.image_name}.npz",
            rgb=rgb.permute(1, 2, 0).cpu().numpy(),
            depth=prediction[depth_key][0].cpu().numpy(),
            alpha=prediction["rend_alpha"][0].cpu().numpy(),
        )
    (output / "model.json").write_text(json.dumps({"gaussians": len(gaussians.get_xyz)}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=30_000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--expected-depth", action="store_true")
    args = parser.parse_args()
    data = Path(args.source_path)
    _, test = validate_split(data)
    if args.stage is not None:
        stage_input(data, args.stage)
    if args.output is not None:
        depth_key = "rend_depth_expected" if args.expected_depth else "surf_depth"
        render_test(model.extract(args), pipeline.extract(args), args.iteration, args.output, test, depth_key)
