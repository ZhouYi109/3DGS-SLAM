"""Audit the fixed-count MID360 pilot on the original camera and LiDAR holdout."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from audit_mid360_instant import edge_sides
from score_mid360_lidar import read_split, render, write_json
from score_mid360_native_rays import renderer
from score_tum_rgbd import load_cloud, tensor
from train_mid360_ray_window import (CandidateBoxes, MODES, matrix_from_scene, optical_thickness,
                                     read_rays, SUPPORT, tolerance)


def error_table(truth, predictions, coverages, regions, frames, draw):
    common = np.logical_and.reduce(list(coverages.values()))
    result = {}
    for region, region_mask in regions.items():
        mask = common & region_mask
        selected_frame = frames[mask]
        count = np.bincount(selected_frame, minlength=draw.shape[1])
        denominator = count[draw].sum(1)
        bootstrap = denominator > 0
        report = dict(total=int(region_mask.sum()), common=int(mask.sum()), methods={}, paired={})
        errors = {name: np.abs(values[mask].astype(float)-truth[mask])
                  for name, values in predictions.items()}
        sums = {}
        for name, err in errors.items():
            covered = region_mask & coverages[name]
            report["methods"][name] = dict(
                coverage=float(covered.sum()/max(1, region_mask.sum())),
                mae_m=float(err.mean()) if len(err) else None,
                rmse_m=float(np.sqrt((err**2).mean())) if len(err) else None,
                over_one_m=float((err > 1.).mean()) if len(err) else None,
            )
            sums[name] = [np.bincount(selected_frame, weights=err**p, minlength=draw.shape[1])
                          for p in (1, 2)]
        comparison = (("input", "base"), ("base", "free"), ("base", "window"), ("free", "window"),
                      ("free", "rank"), ("free", "box"), ("free", "joint"), ("rank", "joint"),
                      ("rank_box", "box"), ("box", "joint"), ("free", "repair"),
                      ("raw", "repair"), ("shrink", "repair"), ("joint", "repair"),
                      ("free", "moment"), ("free", "plane"), ("free", "projected"), ("free", "opacity"),
                      ("free", "footprint"), ("moment", "footprint"), ("plane", "footprint"),
                      ("projected", "footprint"), ("opacity", "footprint"), ("free", "balanced"),
                      ("prune", "moment"), ("prune", "balanced"), ("moment", "balanced"),
                      ("balanced_opacity", "balanced"), ("footprint", "balanced"),
                      ("input", "moment"), ("input", "projected"),
                      ("input", "rgb_teacher"), ("input", "visible_teacher"),
                      ("moment", "visible_teacher"), ("projected", "visible_teacher"),
                      ("rgb_teacher", "visible_teacher"),
                      ("moment", "center"), ("moment", "thin"), ("moment", "align"),
                      ("moment", "center_align"), ("projected", "center_align"),
                      ("input", "adaptive"), ("moment", "adaptive"), ("center", "adaptive"),
                      ("even", "adaptive"), ("geometry", "adaptive"),
                      ("shuffle304", "adaptive"), ("shuffle305", "adaptive"),
                      ("moment", "ray_adaptive"), ("adaptive", "ray_adaptive"),
                      ("shuffle304", "ray_adaptive"), ("shuffle305", "ray_adaptive"),
                      ("geometry", "ray_geometry"), ("ray_geometry", "ray_adaptive"),
                      ("moment", "ray_cap"), ("adaptive", "ray_cap"),
                      ("ray_adaptive", "ray_cap"), ("shuffle304", "ray_cap"), ("shuffle305", "ray_cap"))
        for a, b in comparison:
            if a not in predictions or b not in predictions:
                continue
            report["paired"][f"{b}_minus_{a}"] = [
                np.percentile(((sums[b][p-1][draw[bootstrap]].sum(1)/denominator[bootstrap])**(1/p) -
                               (sums[a][p-1][draw[bootstrap]].sum(1)/denominator[bootstrap])**(1/p))*100,
                              [2.5, 97.5]).tolist() if bootstrap.any() else None for p in (1, 2)
            ]
        result[region] = report
    return result


def camera_audit(original_regions, outputs, names, draw):
    with np.load(original_regions) as arrays:
        truth = arrays["depth"]
        z, sparse, layers, frames = (arrays[k] for k in ("depth", "sparse", "layers", "frame"))
    regions = dict(all=np.ones(len(z), dtype=bool), near=z<5, far=z>=20, sparse=sparse,
                   foreground=layers==1, background=layers==2, far_background=(z>=20) & (layers==2))
    prediction, coverage, rgb = {}, {}, {}
    for name, directory in outputs.items():
        with np.load(directory / "rays.npz") as data:
            if (data["names"].tolist() != names or
                    not np.array_equal(data["counts"], np.bincount(frames, minlength=len(names)))):
                raise ValueError("Camera test rays do not match the E293 regional masks")
            prediction[name] = data["depth"]
            coverage[name] = (data["alpha"] >= .5) & (data["depth"] > 0) & np.isfinite(data["depth"])
        rgb[name] = json.loads((directory / "rgb.json").read_text())
    return dict(rgb=rgb, geometry=error_table(truth, prediction, coverage, regions, frames, draw))


@torch.inference_mode()
def native_audit(verified, names, models, library, draw, merge_support=None):
    beams, border = [], []
    for name in names:
        path = verified / (name + ".npz")
        beam = read_rays(path)
        with np.load(path) as data:
            border.append(edge_sides(data["uv"], beam[:, 6], 12))
        beams.append(beam)
    frame = np.repeat(np.arange(len(beams)), list(map(len, beams)))
    rays = np.concatenate(beams)
    layer = np.concatenate(border)
    gt = rays[:, 6]
    margin = tolerance(gt)
    prediction, coverage, diagnostics, timings = {}, {}, {}, {}
    render_expected = renderer(library)
    for name, path in models.items():
        began = perf_counter()
        scene, _ = load_cloud(path)
        center, scale, opacity = [scene[k].detach().cpu().numpy().astype(np.float64)
                                  for k in ("means", "scales", "opacities")]
        rotation = matrix_from_scene(scene)
        proxy = render_expected(center, scale, rotation, opacity, rays[:, :6].copy())
        prediction[name] = proxy[:, 1]
        coverage[name] = (proxy[:, 0] >= .5) & np.isfinite(proxy[:, 1])
        del proxy
        boxes = CandidateBoxes(library, center, rotation, scale)
        params = (scene["means"], scene["scales"], tensor(rotation), scene["opacities"])
        moments = []
        for start in range(0, len(rays), 16384):
            batch = rays[start:start+16384]
            pairs = boxes.pairs(batch)
            # Bound GPU memory while keeping the CPU neighborhood query batched.
            packed = torch.from_numpy(pairs).cuda()
            cuda_beam = tensor(batch)
            chunks = np.r_[np.arange(0, len(batch), 512), len(batch)]
            pointers = np.searchsorted(np.ascontiguousarray(pairs[:, 0]), chunks)
            for lo, hi, l, r in zip(chunks[:-1], chunks[1:], pointers[:-1], pointers[1:], strict=True):
                offsets = packed[l:r]
                local = torch.column_stack((offsets[:, 0]-lo, offsets[:, 1]))
                moments.append(optical_thickness(cuda_beam[lo:hi], local, *params).cpu().numpy())
        u, v = np.concatenate(moments).T.astype(float)
        earlier, conditional_hit = -np.expm1(-u), -np.expm1(-v)
        window_mass = np.exp(-u)*conditional_hit
        diagnostics[name] = earlier, conditional_hit, window_mass
        timings[name] = perf_counter()-began
        print("Native rays", name, timings[name], flush=True)

    region = dict(all=np.ones(len(gt), dtype=bool), near=gt<5, far=gt>=20, foreground=layer==1,
                  background=layer==2, far_background=(gt>=20) & (layer==2))
    if merge_support is not None:
        with np.load(merge_support) as fixture:
            xyz, radius = fixture["xyz"], fixture["radius"]
        endpoint = rays[:,:3] + gt[:,None]*rays[:,3:6]
        distance, _ = cKDTree(xyz).query(endpoint, workers=6)
        region["merge_surface"] = distance <= .12
        eye = np.broadcast_to(np.eye(3), (len(xyz),3,3))
        extent = np.repeat((radius/SUPPORT)[:,None],3,axis=1)
        bounds = CandidateBoxes(library, xyz, eye, extent)
        eligible = np.zeros(len(rays), dtype=bool)
        for row in range(0, len(rays), 8192):
            links = bounds.pairs(rays[row:row+8192])
            eligible[row+links[:,0]] = True
        region["merge_frustum"] = eligible
        region["merge_background"] = eligible & (layer==2)
    result = error_table(gt, prediction, coverage, region, frame, draw)
    for key, mask in region.items():
        if not mask.any():
            continue
        for name, (pre, hit, mass) in diagnostics.items():
            signed = prediction[name][mask]-gt[mask]
            cov = coverage[name][mask]
            result[key]["methods"][name].update(
                mean_prefix_mass=float(pre[mask].mean()),
                prefix_over_half=float((pre[mask] >= .5).mean()),
                mean_window_mass=float(mass[mask].mean()),
                clear_prefix_and_window=float(((pre[mask] < .5) & (hit[mask] >= .5)).mean()),
                expected_early_fraction=float((cov & (signed < -margin[mask])).mean()),
                expected_window_fraction=float((cov & (np.abs(signed) <= margin[mask])).mean()),
            )
    return dict(seconds_per_map=timings, geometry=result)


def run(args):
    start = perf_counter()
    _, test = read_split(args.packets)
    models = {"input": args.model, **{key: args.pilot / key / "map.ply" for key in MODES}}
    if args.manifest is not None:
        models = {key: Path(path) for key, path in json.loads(args.manifest.read_text()).items()}
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    paths = {key: output / key for key in models}
    n = len(test)
    starts = np.random.default_rng(298).integers(n, size=(2000, (n+7)//8))
    draw = ((starts[:, :, None] + np.arange(8)) % n).reshape(len(starts), -1)[:, :n]
    for key, model in models.items():
        render(args.packets, args.cameras, model, paths[key])
    camera = camera_audit(args.regions, paths, test, draw)
    write_json(output / "camera.json", camera)
    native = native_audit(args.rays, test, models, args.library, draw, args.merge_support)
    write_json(output / "summary.json", dict(camera=camera, native=native, wall_s=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cameras", "packets", "rays", "model", "library", "pilot", "regions", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--merge-support", type=Path)
    run(parser.parse_args())
