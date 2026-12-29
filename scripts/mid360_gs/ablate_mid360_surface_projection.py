"""Separate center, thickness and axis effects in fixed LiDAR-surface merges."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from plyfile import PlyData
import torch

from merge_mid360_surfaces import as_ply, safe_rotation
from score_mid360_lidar import write_json
from score_tum_rgbd import load_cloud, tensor
from train_mid360_ray_window import matrix_from_scene


def covariance(axes, scales):
    frame = axes * scales[:, None, :]
    return frame @ frame.transpose(0, 2, 1)


def run(args):
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    with np.load(args.pairs) as support:
        pairs = support["groups"]
    source, _ = load_cloud(args.reference)
    prefix = len(source["means"]) - pairs.size
    keep = np.ones(len(source["means"]), dtype=bool)
    keep[pairs.ravel()] = False
    moment, _ = load_cloud(args.moment)
    projected, _ = load_cloud(args.projected)
    for model in (moment, projected):
        for key in source:
            if len(model[key]) != prefix + len(pairs):
                raise ValueError("Wrong number of replacements")
            if not torch.allclose(source[key][keep], model[key][:prefix], atol=2e-6, rtol=2e-6):
                raise ValueError(f"Nonedited values changed for {key}")
    for key in ("colors", "opacities"):
        if not torch.equal(moment[key][prefix:], projected[key][prefix:]):
            raise ValueError(f"Expected matching {key} for both controls")
    raw = PlyData.read(args.reference)["vertex"].data
    original = (source["means"].cpu().numpy(), np.column_stack([raw[f"scale_{i}"] for i in range(3)]),
                np.column_stack([raw[f"rot_{i}"] for i in range(4)]), raw["opacity"],
                source["colors"].cpu().numpy())
    axes = matrix_from_scene(moment)[prefix:]
    measured_axes = matrix_from_scene(projected)[prefix:]
    scale = moment["scales"][prefix:].cpu().numpy()
    measured_scale = projected["scales"][prefix:].cpu().numpy()
    moment_cov = covariance(axes, scale)
    normal = measured_axes[:, :, 2]
    normal_projector = normal[:, :, None] * normal[:, None, :]
    tangent_projector = np.eye(3) - normal_projector
    thickness_squared = np.einsum("ni,nij,nj->n", normal, moment_cov, normal)
    sigma_ratio = measured_scale[:, 2] / np.sqrt(thickness_squared)
    # Apply a stretch along the observed surface normal. Tangent covariance
    # and normal/tangent correlation stay unchanged in the surface frame.
    stretch = tangent_projector + sigma_ratio[:, None, None] * normal_projector
    thinned = stretch @ moment_cov @ stretch
    tangent = tangent_projector @ moment_cov @ tangent_projector
    aligned = tangent + thickness_squared[:, None, None] * normal_projector
    rebuilt = tangent + measured_scale[:, 2, None, None] ** 2 * normal_projector
    expected = covariance(measured_axes, measured_scale)
    cov_error = float(np.max(np.abs(rebuilt - expected)))
    if not np.allclose(rebuilt, expected, rtol=2e-4, atol=1e-6):
        raise ValueError("Surface projection does not recover the E301 covariance")
    origin, on_plane = (model["means"][prefix:] for model in (moment, projected))
    displacement = (on_plane - origin).cpu().numpy()
    lateral = displacement - (displacement * normal).sum(1, keepdims=True) * normal
    lateral_error = float(np.linalg.norm(lateral, axis=1).max())
    if lateral_error > 1e-5:
        raise ValueError("Surface projection should change only the normal position")
    merged_color = moment["colors"][prefix:].cpu().numpy()
    merged_alpha = moment["opacities"][prefix:]
    prep = perf_counter() - start
    manifest = dict(input=str(args.reference), moment=str(args.moment), projected=str(args.projected))
    times = {}
    for key, xyz, matrix in (("center", on_plane, None), ("thin", origin, thinned),
                             ("align", origin, aligned), ("center_align", on_plane, aligned)):
        began = perf_counter()
        if matrix is None:
            rotation, scales = axes, scale
        else:
            eigenvalues, rotation = np.linalg.eigh(matrix)
            if (eigenvalues <= 0).any():
                raise ValueError(f"Nonpositive covariance for {key}")
            scales = np.sqrt(eigenvalues[:, ::-1])
            rotation = safe_rotation(rotation[:, :, ::-1])
            if not np.allclose(covariance(rotation, scales), matrix, rtol=2e-4, atol=1e-7):
                raise ValueError(f"Covariance changed after axis decomposition for {key}")
        path = args.output / f"{key}.ply"
        as_ply(path, original, pairs, (xyz, tensor(scales), tensor(rotation), merged_alpha), merged_color)
        manifest[key] = str(path)
        times[key] = perf_counter() - began
    write_json(args.output / "manifest.json", manifest)
    quantiles = [.1, .5, .9, .99]
    write_json(args.output / "projection.json", dict(pairs=len(pairs), gaussians=prefix+len(pairs),
               prep_seconds=prep, export_seconds=times, wall_seconds=perf_counter()-start,
               quantiles=quantiles,
               normal_displacement_m=np.quantile(np.linalg.norm(displacement, axis=1), quantiles).tolist(),
               original_normal_sigma_m=np.quantile(np.sqrt(thickness_squared), quantiles).tolist(),
               projected_normal_sigma_m=np.quantile(measured_scale[:, 2], quantiles).tolist(),
               covariance_check_m2=cov_error, lateral_residual_m=lateral_error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "moment", "projected", "pairs", "output"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
