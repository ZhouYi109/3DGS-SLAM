"""Build a single map by grouping source-visible observations at resolved scales."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from bench import BASE, DATA, RUN, clock, load_scans, path
from cover import evidence, multiscale, quantize
from run_cover import optimize
from surface import eigen, frame, observations, quat, total, unit, voxel
from trial import evaluate, take


SIDES = (.64, .32, .16, .08, .04)
PHOTO_RMS = .065


def fold_scans(names):
    scans = load_scans(DATA, Path("../FAST-LIVO2/runs"), set(names))
    if set(scans) != set(names):
        raise ValueError("The sensor cache must use exactly the 331 source frames")
    return [torch.as_tensor(np.concatenate([scans[name] for j, name in enumerate(names)
                                           if (j//12)%2 == fold]), device="cuda", dtype=torch.float32)
            for fold in (0, 1)]


def group_fold(relative, weights, ids, mask, cells):
    masked = weights*mask
    mass = total(masked, ids, cells)
    center = total(relative*masked[:, None], ids, cells)/mass.clamp_min(1e-9)[:, None]
    counts = total(mask.to(weights.dtype), ids, cells)
    return center, counts


def sensor_fit(points, side, keys, center, normal, distance):
    code = voxel(points, side)
    j = torch.searchsorted(keys, code).clamp_max(len(keys)-1)
    active = keys[j] == code
    point, group = points[active], j[active]
    rho = ((point-center[group])*normal[group]).sum(1)
    count = total(torch.ones_like(rho), group, len(keys))
    offset = total(rho, group, len(keys))/count.clamp_min(1)
    rms = (total(rho.square(), group, len(keys))/count.clamp_min(1)).sqrt()
    return count >= 4, offset, rms <= 1.5*distance


def merge_level(points, weights, normals, photo, source_color, folds, distance, footprint, side, sensor, final):
    code, ids, count = torch.unique(voxel(points, side), return_inverse=True, return_counts=True)
    count_cells = len(code)
    anchor = (points/side).floor()*side
    relative = points - anchor
    mass = total(weights, ids, count_cells)
    denom = mass.clamp_min(1e-9)
    mean = total(relative*weights[:, None], ids, count_cells)/denom[:, None]
    location = mean + total(anchor*weights[:, None], ids, count_cells)/denom[:, None]
    delta = relative - mean[ids]
    moment = (delta[:, :, None]*delta[:, None, :]).flatten(1)
    covariance = (total(moment*weights[:, None], ids, count_cells)/denom[:, None]).view(-1, 3, 3)
    values, rotation = eigen(covariance)
    values = values.clamp_min(0.)
    normal = rotation[:, :, 0]
    aligned = (normals*normal[ids]).sum(1).abs()
    mean_alignment = total(aligned*weights, ids, count_cells)/denom
    mean_dist = total(distance*weights, ids, count_cells)/denom
    sensor_noise = .018+.0025*mean_dist
    fit_rms = values[:, 0].sqrt()
    rgb = total(photo*weights[:, None], ids, count_cells)/denom[:, None]
    rgb_source = total(source_color*weights[:, None], ids, count_cells)/denom[:, None]
    rgb_err = (rgb[ids]-photo).square().mean(1)
    rgb_rms = (total(rgb_err*weights, ids, count_cells)/denom).sqrt()
    ma, ca = group_fold(relative, weights, ids, folds == 0, count_cells)
    mb, cb = group_fold(relative, weights, ids, folds == 1, count_cells)
    normal_gap = ((ma-mb)*normal).sum(1).abs()
    seen_a, offset_a, agrees_a = sensor_fit(sensor[0], side, code, location, normal, sensor_noise)
    seen_b, offset_b, agrees_b = sensor_fit(sensor[1], side, code, location, normal, sensor_noise)
    lidar_confirmed = seen_a & seen_b & agrees_a & agrees_b
    contradicted = (seen_a & ~agrees_a) | (seen_b & ~agrees_b)
    conditions = {
        "cross_fold_observations": (ca >= 3) & (cb >= 3),
        "orthogonal_spread": fit_rms <= sensor_noise,
        "fold_agreement": normal_gap <= sensor_noise,
        "normal_agreement": mean_alignment > .80,
        "two_dimensional_support": values[:, 1] > 3*values[:, 0],
        "appearance_consistency": rgb_rms <= PHOTO_RMS,
        "no_lidar_conflict": ~contradicted,
    }
    rejected = torch.stack([~value for value in conditions.values()])
    missed = rejected.sum(0)
    resolved_sheet = missed == 0
    # Stop where the source cannot resolve a finer footprint. Keep these
    # low-evidence cells explicit even when they have no independent fit.
    minimum = footprint.new_full((count_cells,), torch.inf)
    minimum.scatter_reduce_(0, ids, footprint, "amin", include_self=True)
    at_resolution = side <= minimum
    keep = resolved_sheet | at_resolution
    if final:
        keep[:] = True
    # Only use consensual LiDAR support for a normal displacement, and
    # limit it to the observed source uncertainty.
    shift = torch.where(resolved_sheet & lidar_confirmed,
                        ((offset_a+offset_b)*.5).clamp(-sensor_noise, sensor_noise), 0.)
    location = location + shift[:, None]*normal
    axes = rotation[:, :, [2, 1, 0]]
    axes[:, :, 2] = torch.linalg.cross(axes[:, :, 0], axes[:, :, 1])
    tangent = (1.55*values[:, [2, 1]].sqrt()).clamp(min=.18*side, max=.73*side)
    if bool((count < 3).any()):
        sparse = count < 3
        aligned_normal = torch.where((normals*normal[ids]).sum(1, keepdim=True) < 0., -normals, normals)
        average_normal = unit(total(aligned_normal*weights[:, None], ids, count_cells)[sparse])
        good = average_normal.square().sum(1, keepdim=True) > .9
        average_normal = torch.where(good, average_normal, normal[sparse])
        u, v = frame(average_normal)
        axes[sparse] = torch.stack((u, v, average_normal), dim=2)
        tangent[sparse] = torch.maximum(tangent[sparse].mean(1, keepdim=True),
                                       tangent.new_tensor(.20*side))
    thin = (.004+fit_rms).clamp_max(.20*side)
    general = (.006+fit_rms).clamp(.10*side, .38*side)
    thickness = torch.where(resolved_sheet, thin, general)[:, None]
    color = torch.where((count > 1)[:, None], rgb, rgb_source)
    shape = dict(xyz=location[keep], rgb=color[keep],
                 quat=quat(axes[keep]), scale=torch.cat((tangent[keep], thickness[keep]), 1),
                 opacity=location.new_full((int(keep.sum()),), .62))
    stats = dict(side=side, cells=count_cells, accepted=int(keep.sum()),
                 resolved=int((keep & resolved_sheet).sum()),
                 with_lidar=int((keep & resolved_sheet & lidar_confirmed).sum()),
                 contradicted=int(contradicted.sum()), represented=int(count[keep].sum()),
                 failure_counts=dict(zip(conditions, rejected.sum(1).tolist(), strict=True)),
                 only_failure_counts=dict(zip(conditions, (rejected & (missed == 1)).sum(1).tolist(),
                                              strict=True)))
    return ~keep[ids], shape, stats


@torch.no_grad()
def adaptive(data, z, a, scans):
    source = {**data, "pred": torch.cat((data["pred"][..., :3], torch.stack((z, a), -1).half()), -1)}
    xyz, normal, color, agreement, distance, pixels = observations(source, with_pixels=True)
    del source
    photo = data["photo"][pixels].float()
    folds = (pixels[0]//12)%2
    range_m = distance[:, 0]
    footprint = (3.5*range_m/data["k"][0, 0]).clamp_min(SIDES[-1])
    features = xyz, agreement[:, 0], normal, photo, color, folds, range_m, footprint
    samples = len(xyz)
    outputs, history = [], []
    for h in SIDES:
        remaining, model, statistics = merge_level(*features, h, scans, h == SIDES[-1])
        outputs.append(model)
        history.append(statistics)
        if not bool(remaining.any()):
            break
        features = tuple(value[remaining] for value in features)
    model = {key: torch.cat([block[key] for block in outputs]) for key in outputs[0]}
    if sum(v["represented"] for v in history) != samples or any(not torch.isfinite(v).all() for v in model.values()):
        raise ValueError("Expected a finite partition of the source observations")
    return model, dict(observations=samples, hierarchy=history,
                       confirmed=sum(v["with_lidar"] for v in history),
                       unresolved=sum(v["accepted"]-v["resolved"] for v in history))


def write_json(file, value):
    file.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def run(exp, steps):
    start = clock()
    job = path(exp)
    if (job / "build.json").exists():
        raise FileExistsError(exp)
    protocol = json.loads((BASE/"protocol.json").read_text())
    names = protocol["keyframes"]
    tests = [n for group in protocol["submaps"] for n in group["tests"]]
    if len(names) != 331 or len(set(tests)) != 992 or set(names) & set(tests):
        raise ValueError("Training and holdout protocol changed")
    source = json.loads((RUN/"E069/merge.json").read_text())
    data = take(path("E087")/"rays.pt")
    hits = take(path("E136")/"hits.pt")
    if data["names"] != names or hits["names"] != names:
        raise ValueError("Source and LiDAR cache frames do not match the protocol")
    scans = fold_scans(names)
    z, a = evidence(data["pred"], hits["depth"])
    prepared = clock()
    models = {}
    began = clock()
    variable, detail = adaptive(data, z, a, scans)
    models["adaptive"] = (variable, detail, clock()-began)
    count = len(variable["xyz"])
    print(exp, "autonomous count", count, "source observations", detail["observations"], flush=True)
    began = clock()
    torch.manual_seed(711)
    fixed, detail = quantize(data, z, a, count, 1)
    detail["anchored"] = multiscale(fixed, hits["points"], .025)
    models["matched"] = (fixed, detail, clock()-began)
    report = {}
    for key, (model, detail, build_s) in models.items():
        out = job/key
        out.mkdir(exist_ok=False)
        began = clock()
        torch.manual_seed(711)
        fitted = optimize(model, data, z, a, steps, "spread", .85, False, .22) if steps else model
        refine_s = clock()-began
        wrote = clock()
        torch.save({k:v.cpu() for k,v in fitted.items() if k in ("xyz", "scale", "quat", "rgb", "opacity")},
                   out/"map.pt")
        write_s = clock()-wrote
        report[key] = dict(count=count, source_count=source["gaussians"], steps=steps, keys=len(names),
                           build_s=build_s, refine_s=refine_s, write_s=write_s, details=detail)
        write_json(out/"summary.json", report[key])
        models[key] = fitted
    write_json(job/"build.json", dict(prep_s=prepared-start, generation_wall_s=clock()-start,
                                     original_train=names, frozen_tests=tests, methods=report))
    for key, model in models.items():
        out = job/key
        result = evaluate(model,out,data)
        report[key].update(**result, total_scope_s=prepared-start+report[key]["build_s"]
                           +report[key]["refine_s"]+report[key]["write_s"]+result["test_s"])
        with (out/"metrics.csv").open() as handle:
            if [r["image"] for r in csv.DictReader(handle)] != tests:
                raise ValueError("Per-view evaluation changed the frozen test order")
        write_json(out/"summary.json", report[key])
    write_json(job/"summary.json", dict(wall_s=clock()-start, methods=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--steps", type=int, default=1100)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.experiment, args.steps)
