"""Use surface-aligned initial covariances in the native InstantGS trainer."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
from scene import GaussianModel


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--surface-init", type=Path, required=True)
    parser.add_argument("--surface-report", type=Path, required=True)
    args, instant_args = parser.parse_known_args()
    original = GaussianModel.create_from_pcd
    with np.load(args.surface_init) as data:
        xyz, planar, spread, rotations = (data[key] for key in ("xyz", "planar", "spread", "rotation"))

    @torch.no_grad()
    def initialize(model, pcd, spatial_lr_scale, opacity):
        original(model, pcd, spatial_lr_scale, opacity)
        if not np.array_equal(xyz, pcd.points):
            raise ValueError("Surface covariance rows must match InstantGS seed rows")
        params = model.gaussian_parameters
        mask = torch.as_tensor(planar, device=params.scaling.device)
        if not mask.any():
            raise ValueError("No supported planar seed points")
        original_scale = params.scaling[mask, 0].exp()
        spread_tensor = torch.as_tensor(spread[planar], device=original_scale.device)
        aspect = (spread_tensor[:, 1] / spread_tensor[:, 2]).clamp(.5, 1.)
        tangent_x = original_scale / aspect.sqrt()
        tangent_y = original_scale * aspect.sqrt()
        # A planar neighborhood can support a thin normal axis within the local sampling scale.
        normal = torch.minimum(spread_tensor[:, 0].clamp_min(.001), .65 * tangent_y)
        scales = torch.stack((tangent_x, tangent_y, normal), dim=-1)
        params.scaling[mask] = scales.log()
        params.rotation[mask] = torch.as_tensor(rotations[planar], device=normal.device, dtype=normal.dtype)
        report = dict(
            initialized=int(mask.sum()), median_normal_m=float(normal.median()),
            median_normal_to_tangent=float((normal / original_scale).median()),
        )
        args.surface_report.write_text(json.dumps(report, indent=2) + "\n")

    GaussianModel.create_from_pcd = initialize
    sys.argv = ["train.py", *instant_args]
    runpy.run_path("train.py", run_name="__main__")


if __name__ == "__main__":
    main()
