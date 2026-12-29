"""Compare additive visibility protection on a shared pool of frozen map edits."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
import torch

from score_mid360_lidar import read_split, write_json
from score_tum_rgbd import PlyData, load_cloud, tensor
from train_mid360_ray_window import CandidateBoxes, matrix_from_scene, pair_optical_thickness, read_rays


FIELDS = ("x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity")
GROUP_SIZE = 16
PREFIX_MARGIN = .02
ROW_BATCH = 2048


def morton_groups(xyz):
    local = xyz - xyz.min(axis=0)
    quantized = np.rint(local*((2**20-1)/local.max())).astype(np.uint64)
    codes = np.zeros(len(xyz), dtype=np.uint64)
    for bit in range(20):
        for axis in range(3):
            codes |= ((quantized[:, axis] >> bit) & 1) << (3*bit + axis)
    order = np.argsort(codes, kind="stable")
    labels = np.empty(len(xyz), dtype=np.int32)
    labels[order] = np.arange(len(xyz))//GROUP_SIZE
    return labels


def read_inputs(path_a, path_b):
    a, b = (PlyData.read(path) for path in (path_a, path_b))
    av, bv = a["vertex"].data, b["vertex"].data
    if av.shape != bv.shape or av.dtype != bv.dtype:
        raise ValueError("Proposal maps have different vertex layouts")
    invariant = [key for key in av.dtype.names if key not in FIELDS]
    if any(not np.array_equal(av[key], bv[key]) for key in invariant):
        raise ValueError("Proposal maps must preserve vertex order, rotations, and appearance")
    if any(not np.array_equal(a[e.name].data, b[e.name].data) for e in a.elements if e.name != "vertex"):
        raise ValueError("Proposal maps have different shared PLY elements")
    return a, b


def sample_training(data, path, count):
    names, test = read_split(data)
    if (len(names), len(test)) != (1157, 166):
        raise ValueError("Expected the frozen MID360 split")
    rng = np.random.default_rng(299)
    sets = {"select": [], "reserved": []}
    frames = {key: [] for key in sets}
    for index, name in enumerate(names):
        rays = read_rays(path / (name+".npz"))
        take = rng.choice(len(rays), min(count, len(rays)), replace=False)
        key = "reserved" if (index//40) % 4 == 3 else "select"
        sets[key].append(rays[take])
        frames[key].append(name)
    return {key: np.concatenate(rows) for key, rows in sets.items()}, frames


@torch.inference_mode()
def sensitivity(rays, boxes, labels, models):
    group_count = int(labels.max())+1
    labels = torch.from_numpy(labels).cuda()
    all_baseline, all_rows, all_columns, all_deltas = [], [], [], []
    candidate_count = 0
    index_s, integrate_s = 0., 0.
    for row in range(0, len(rays), ROW_BATCH):
        began = perf_counter()
        beam = rays[row:row+ROW_BATCH]
        selected = boxes.pairs(beam)
        rays_gpu, pairs = tensor(beam), torch.from_numpy(selected).cuda()
        candidate_count += len(selected)
        index_s += perf_counter()-began
        began = perf_counter()
        indices, gaussian = pairs.T
        first, second = (pair_optical_thickness(rays_gpu, pairs, *model) for model in models)
        baseline = rays_gpu.new_zeros((len(beam), 2), dtype=torch.float64).index_add(
            0, indices, first.double())
        change = second.double()-first.double()
        nonzero = (change != 0.).any(1)
        keys = indices[nonzero].long()*group_count + labels[gaussian[nonzero]]
        keys, inverse = keys.unique(return_inverse=True)
        delta = change.new_zeros((len(keys), 2)).index_add(0, inverse, change[nonzero])
        all_baseline.append(baseline.cpu().numpy())
        all_rows.append((row+keys//group_count).cpu().numpy())
        all_columns.append((keys % group_count).cpu().numpy())
        all_deltas.append(delta.cpu().numpy())
        integrate_s += perf_counter()-began
    reference = np.concatenate(all_baseline)
    rows, columns = np.concatenate(all_rows), np.concatenate(all_columns)
    delta = np.concatenate(all_deltas)
    matrices = [csr_matrix((value, (rows, columns)), shape=(len(rays), group_count)) for value in delta.T]
    for matrix in matrices:
        matrix.eliminate_zeros()
    report = dict(candidates=candidate_count, ray_group_pairs=len(rows), index_s=index_s,
                  integrate_s=integrate_s)
    return reference, matrices, (rows, columns, delta), report


def mass(prefix, window):
    return np.exp(-np.maximum(prefix, 0.))*(-np.expm1(-np.maximum(window, 0.)))


def rank_by_hit(reference, pairs, n_groups):
    """Score each group by its isolated first-hit mass increment at the reference."""
    rows, columns, delta = pairs
    c = reference[rows]
    before = mass(*c.T)
    after = mass(*(c+delta).T)
    return np.bincount(columns, weights=after-before, minlength=n_groups)


def prune(signed, scores, strategy):
    """Start from all positive proposals and remove groups tied to exceeded rays."""
    positive = signed.maximum(0.)
    risk_matrix = signed if strategy == "joint" else positive
    accept = scores > 0.
    trace = []
    scale = np.median(scores[accept]) if accept.any() else 1.
    while accept.any():
        change = risk_matrix @ accept.astype(float)
        excess = np.maximum(change-(PREFIX_MARGIN-1e-9), 0.)
        violation = excess > 0.
        trace.append([int(accept.sum()), int(violation.sum()), float(excess.max(initial=0.))])
        if not violation.any():
            return accept, trace
        risk = positive[violation]
        total = risk @ accept.astype(float)
        responsibility = risk.T @ (excess[violation] / np.maximum(total, 1e-12))
        priority = np.zeros_like(scores)
        priority[accept] = responsibility[accept]/(scores[accept]+scale)
        causal = np.flatnonzero(priority>0.)
        if not len(causal):
            raise RuntimeError("Violated protection requires a positive contributor")
        order = causal[np.argsort(-priority[causal], kind="stable")]
        accept[order[:max(1, (len(order)+4)//5)]] = False
    return accept, trace


def quantify(graph, selected):
    reference, (before, within), _, _ = graph
    active = selected.astype(float)
    delta_u = before @ active
    new_uv = reference + np.column_stack((delta_u, within @ active))
    protected = (reference[:, 0] < np.log(2.)) & (reference[:, 1] >= np.log(2.))
    decay = mass(*new_uv.T)-mass(*reference.T)
    violation = delta_u > PREFIX_MARGIN
    return dict(rays=len(reference), protected=int(protected.sum()),
                violations_protected=int((protected & violation).sum()),
                violations_all=int(violation.sum()),
                max_delta_u_protected=float(delta_u[protected].max(initial=0.)),
                mean_delta_hit_protected=float(decay[protected].mean()) if protected.any() else None,
                mean_delta_hit_all=float(decay.mean()))


def write_selection(reference, candidate, labels, selected, destination):
    take = selected[labels]
    output = reference["vertex"].data
    original = {key: output[key][take].copy() for key in FIELDS}
    try:
        for key in FIELDS:
            output[key][take] = candidate["vertex"].data[key][take]
        reference.write(destination)
    finally:
        for key in FIELDS:
            output[key][take] = original[key]
    return int(take.sum())


@torch.inference_mode()
def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    checkpoint_a, checkpoint_b = read_inputs(args.reference, args.candidate)
    scene_a, scene_b = [load_cloud(path)[0] for path in (args.reference, args.candidate)]
    xyz = scene_a["means"].cpu().numpy()
    labels = morton_groups(xyz)
    n_groups = int(labels.max()) + 1
    rotations = [matrix_from_scene(scene) for scene in (scene_a, scene_b)]
    alternative = (scene_b["means"].cpu().numpy(), rotations[1], scene_b["scales"].cpu().numpy())
    boxes = CandidateBoxes(args.library, xyz, rotations[0], scene_a["scales"].cpu().numpy(),
                           alternative=alternative)
    parameters = [(scene["means"], scene["scales"], tensor(rotation), scene["opacities"])
                  for scene, rotation in zip((scene_a, scene_b), rotations, strict=True)]
    beams, frames = sample_training(args.packets, args.rays, args.rays_per_frame)
    preparation = perf_counter()-started
    clock = perf_counter()
    selection_graph = sensitivity(beams["select"], boxes, labels, parameters)
    graph_time = perf_counter()-clock
    reference, (prefix, _), pairs, _ = selection_graph
    protected = (reference[:, 0] < np.log(2.)) & (reference[:, 1] >= np.log(2.))
    if not protected.any():
        raise ValueError("No trusted reference rays available for selection")
    guarded = prefix[protected]
    scores = rank_by_hit(reference, pairs, n_groups)
    # Leave the last incomplete packet out of every selector for exact edit matching.
    if len(labels) % GROUP_SIZE:
        scores[-1] = 0.
    eligible = np.flatnonzero(scores > 0.)
    order = eligible[np.argsort(-scores[eligible], kind="stable")]
    args.output.mkdir(parents=True, exist_ok=False)
    timings, traces, masks = {}, {}, {}
    for strategy in ("box", "joint"):
        clock = perf_counter()
        masks[strategy], traces[strategy] = prune(guarded, scores, strategy)
        timings[strategy] = perf_counter()-clock
    masks["rank"] = np.isin(np.arange(n_groups), order[:masks["joint"].sum()])
    masks["rank_box"] = np.isin(np.arange(n_groups), order[:masks["box"].sum()])
    models = dict(free=str(args.reference.resolve()), window=str(args.candidate.resolve()))
    counts = {}
    for strategy, mask in masks.items():
        path = args.output / f"{strategy}.ply"
        clock = perf_counter()
        counts[strategy] = write_selection(checkpoint_a, checkpoint_b, labels, mask, path)
        models[strategy] = str(path.resolve())
        timings[strategy+"_write_s"] = perf_counter()-clock
    assert counts["rank"] == counts["joint"] and counts["rank_box"] == counts["box"]
    masks["window"] = np.ones(n_groups, dtype=bool)
    on_select = {key: quantify(selection_graph, mask) for key, mask in masks.items()}
    if on_select["joint"]["violations_protected"] or on_select["box"]["violations_protected"]:
        raise RuntimeError("Edited map did not pass the exact signed-prefix test")
    write_json(args.output / "manifest.json", models)
    stage_wall = perf_counter()-started
    print(dict(proposal_groups=n_groups, eligible=len(eligible), edited=counts,
               decision_s=timings, preparation_s=preparation, build_graph_s=graph_time,
               selection_wall_s=stage_wall, selection_rays=selection_graph[3]), flush=True)
    reserve_graph = sensitivity(beams["reserved"], boxes, labels, parameters)
    on_reserve = {key: quantify(reserve_graph, mask) for key, mask in masks.items()}
    np.savez_compressed(args.output / "accepted.npz", gaussian_group=labels, scores=scores, **masks)
    write_json(args.output / "selection.json", dict(
        group_size=GROUP_SIZE, groups=n_groups, gaussians=len(labels), eligible=len(eligible),
        edits=counts, shared_edited_groups_with_rank=int((masks["rank"] & masks["joint"]).sum()),
        tolerance=PREFIX_MARGIN, sample_frames=frames,
        select_graph=selection_graph[3], reserve_graph=reserve_graph[3], selection_audit=on_select,
        reserved_audit=on_reserve, select_trace=traces, per_arm_s=timings, preparation_s=preparation,
        build_graph_s=graph_time, selection_wall_s=stage_wall, wall_s=perf_counter()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("packets", "rays", "reference", "candidate", "library", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--rays-per-frame", type=int, default=128)
    run(parser.parse_args())
