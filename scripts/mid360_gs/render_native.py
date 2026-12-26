"""Render the official Gaussian-LIC2 and LM exports on a frozen test manifest."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from gaussian_renderer import GaussianModel
from render import render_set
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
from scene.dataset_readers import readColmapCameras
from utils.camera_utils import cameraList_from_camInfos

data, run, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
names = (data / "test.txt").read_text().splitlines()
camera_file = "images.bin" if tag == "lm" else "images_fast.bin"
extr = read_extrinsics_binary(str(data / "sparse/0" / camera_file))
intr = read_intrinsics_binary(str(data / "sparse/0/cameras.bin"))
selected = {k: v for k, v in extr.items() if v.name in set(names)}
assert len(selected) == len(names)
infos = readColmapCameras(selected, intr, str(data / "images"))
by_name = {info.image_name: info for info in infos}
views = cameraList_from_camInfos([by_name[Path(n).stem] for n in names], 1.0,
                                SimpleNamespace(resolution=1, data_device="cuda"))
with torch.no_grad():
    model = GaussianModel(3, optimizer_type="default")
    model.load_ply(str(run / "map/point_cloud.ply"))
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    render_set(str(run), "test", 0, views, model, pipe, torch.zeros(3, device="cuda"),
               SimpleNamespace(mult=0.5))
