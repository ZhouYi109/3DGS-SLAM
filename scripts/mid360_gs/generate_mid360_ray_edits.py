"""Generate surface updates from a hit ray and a conflicting free-space ray."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from score_mid360_lidar import write_json
from score_tum_rgbd import load_cloud, tensor
from select_mid360_ray_edits import (FIELDS, GROUP_SIZE, PREFIX_MARGIN, ROW_BATCH, mass,
                                    morton_groups, read_inputs, sample_training, sensitivity)
from train_mid360_ray_window import (LOGIT, LOG_SCALE, MOVE, CandidateBoxes, matrix_from_scene,
                                     optical_thickness, pair_optical_thickness)


UNITS = np.array([MOVE, MOVE, MOVE, LOG_SCALE, LOG_SCALE, LOG_SCALE, LOGIT], dtype=np.float32)
WITNESS_EPS = 2e-6


def witness_maximum(groups, rows, values, count, minimum):
    """One supported witness per group with an explicit tie break by ray row."""
    highest = np.full(count, minimum)
    np.maximum.at(highest, groups, values)
    valid = (values > minimum) & (values == highest[groups])
    picked = np.full(count, np.iinfo(np.int64).max)
    np.minimum.at(picked, groups[valid], rows[valid])
    picked[picked == np.iinfo(np.int64).max] = -1
    return picked


def build_witnesses(reference, pairs, count):
    rows, groups, delta = pairs
    clean = (reference[:, 0] < np.log(2.)) & (reference[:, 1] >= np.log(2.))
    allowed = clean[rows]
    prefix = witness_maximum(groups[allowed], rows[allowed], delta[allowed, 0], count, WITNESS_EPS)
    # Find the ray on which this group's isolated edit best improves first-hit mass.
    base_uv = reference[rows]
    gain = mass(*(base_uv+delta).T)-mass(*base_uv.T)
    hit = witness_maximum(groups, rows, gain, count, WITNESS_EPS)
    return prefix, hit


def integrate_group(normalized, beams, pairs, rotation, units):
    values = normalized.reshape(-1, len(UNITS))*units
    values = pair_optical_thickness(beams, pairs, values[:, :3], values[:, 3:6].exp(), rotation,
                                    values[:, 6].sigmoid())
    return values.reshape(-1, GROUP_SIZE, 2).sum(dim=1)


def gradient_step(prefix_grad, hit_grad, has_hit, excess):
    """Remove the hit-gradient component from the correction where possible."""
    a = prefix_grad.flatten(1)
    b = hit_grad.flatten(1)
    b_norm = (b*b).sum(dim=1, keepdim=True)
    tangent = a - (a*b).sum(dim=1, keepdim=True)/b_norm.clamp_min(1e-20)*b
    gain = (tangent*a).sum(dim=1, keepdim=True)
    a_norm = (a*a).sum(dim=1, keepdim=True)
    feasible = has_hit[:, None] & (b_norm > 1e-20) & (gain > 1e-6*a_norm)
    direction = torch.where(feasible, tangent, a)
    arm = (direction*a).sum(dim=1).clamp_min(1e-20)
    return (direction*(excess/arm)[:, None]).reshape_as(prefix_grad)


def repair_group(initial, candidate, rotation, beams, target_beams, has_hit):
    count = len(initial)
    beam_id = torch.arange(count, device=initial.device).repeat_interleave(GROUP_SIZE)
    gaussians = torch.arange(count*GROUP_SIZE, device=initial.device)
    pairs = torch.column_stack((beam_id, gaussians))
    units = tensor(UNITS)
    radius = (candidate-initial).flatten(1).norm(dim=1).clamp_min(1e-10)
    radius = radius[:, None, None]

    def evaluate(values, ray):
        return integrate_group(values, ray, pairs, rotation, units)

    orig = evaluate(initial, beams)[:, 0]
    before = evaluate(candidate, beams)[:, 0] - orig
    current = candidate.detach()
    for _ in range(3):
        params = current.detach().requires_grad_(True)
        prefix = evaluate(params, beams)[:, 0]
        hit = evaluate(params, target_beams)[:, 1]
        a = torch.autograd.grad(prefix.sum(), params)[0]
        b = torch.autograd.grad(hit.sum(), params)[0]
        with torch.no_grad():
            excess = (prefix-orig-WITNESS_EPS).clamp_min(0.)
            correction = gradient_step(a, b, has_hit, excess)
            length = correction.flatten(1).norm(dim=1)[:, None, None]
            correction = correction * (radius/length.clamp_min(1e-10)).clamp_max(1.)
            step = current-correction-initial
            length = step.flatten(1).norm(dim=1)[:, None, None]
            current = initial + step*(radius/length.clamp_min(1e-10)).clamp_max(1.)

    with torch.no_grad():
        chosen = initial.clone()
        passed = torch.zeros(count, dtype=torch.bool, device=initial.device)
        for fraction in (1., .75, .5, .25, .125):
            proposal = initial+fraction*(current-initial)
            ok = (evaluate(proposal, beams)[:, 0]-orig <= 2*WITNESS_EPS) & ~passed
            chosen = torch.where(ok[:, None, None], proposal, chosen)
            passed |= ok
        after = evaluate(chosen, beams)[:, 0]-orig
    return chosen, before, after


def parameters(ply):
    return np.column_stack([ply["vertex"].data[key] for key in FIELDS])


def write_map(ply, data, chosen, output):
    points = ply["vertex"].data
    old = parameters(ply)[chosen]
    try:
        for key, column in zip(FIELDS, data.T, strict=True):
            points[key][chosen] = column
        ply.write(output)
    finally:
        for key, column in zip(FIELDS, old.T, strict=True):
            points[key][chosen] = column


def as_parameters(scene, rotation):
    return scene["means"].detach(), scene["scales"].detach(), tensor(rotation), scene["opacities"].detach()


def xyz_support(scene, rotation):
    return scene["means"].detach().cpu().numpy(), rotation, scene["scales"].detach().cpu().numpy()


@torch.inference_mode()
def score_train(library, beams, model, name, reference_fit, reference_reserve):
    started = perf_counter()
    scene, _ = load_cloud(model)
    rotation = matrix_from_scene(scene)
    box = CandidateBoxes(library, *xyz_support(scene, rotation))
    values = as_parameters(scene, rotation)
    result = {}
    for key, base in (("select", reference_fit), ("reserved", reference_reserve)):
        records = []
        rays = beams[key]
        for start in range(0, len(rays), ROW_BATCH):
            beams_cpu = rays[start:start+ROW_BATCH]
            selected = box.pairs(beams_cpu)
            gpu = tensor(beams_cpu)
            pairs = torch.from_numpy(selected).cuda()
            records.append(optical_thickness(gpu, pairs, *values).cpu().numpy())
        current = np.concatenate(records).astype(float)
        if base is None:
            result[key] = current
            continue
        delta = current[:, 0]-base[:, 0]
        protected = (base[:, 0] < np.log(2.)) & (base[:, 1] >= np.log(2.))
        violated = delta > PREFIX_MARGIN
        gain = mass(*current.T)-mass(*base.T)
        result[key] = dict(rays=len(rays), protected=int(protected.sum()),
                           violations_protected=int((violated & protected).sum()),
                           mean_hit_mass=float(mass(*current.T).mean()),
                           mean_delta_hit=float(gain.mean()),
                           max_delta_u_protected=float(delta[protected].max(initial=0.)))
    result["score_s"] = perf_counter()-started
    print("Training-ray audit", name, result["score_s"], flush=True)
    return result


def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    ply_a, ply_b = read_inputs(args.reference, args.candidate)
    a_scene, b_scene = (load_cloud(p)[0] for p in (args.reference, args.candidate))
    a_rot, b_rot = (matrix_from_scene(s) for s in (a_scene, b_scene))
    xyz = a_scene["means"].detach().cpu().numpy()
    labels = morton_groups(xyz)
    with np.load(args.selections) as source:
        if not np.array_equal(labels, source["gaussian_group"]):
            raise ValueError("E299 selection indices do not match the reference PLY")
        groups = np.flatnonzero(source["rank"])
    gaussian = np.argsort(labels, kind="stable")
    members = gaussian[(groups[:, None]*GROUP_SIZE)+np.arange(GROUP_SIZE)]
    a, b = (parameters(ply)[members]/UNITS for ply in (ply_a, ply_b))
    x0, x1 = map(tensor, (a, b))
    rot = tensor(a_rot[members].reshape(-1, 3, 3))
    beams, frames = sample_training(args.packets, args.rays, args.rays_per_frame)
    tree = CandidateBoxes(args.library, *xyz_support(a_scene, a_rot),
                          alternative=xyz_support(b_scene, b_rot))
    clock = perf_counter()
    reference, _, pairs, index_report = sensitivity(
        beams["select"], tree, labels, (as_parameters(a_scene, a_rot), as_parameters(b_scene, b_rot)))
    graph_s = perf_counter()-clock
    clock = perf_counter()
    block, hit = build_witnesses(reference, pairs, int(labels.max())+1)
    block, hit = block[groups], hit[groups]
    active = np.flatnonzero(block >= 0)
    repaired = x1.clone()
    before, after = [], []
    for offset in range(0, len(active), 512):
        batch = active[offset:offset+512]
        # A missing target witness leaves the ordinary prefix correction enabled.
        hit_beams = tensor(beams["select"][np.maximum(hit[batch], 0)])
        block_beams = tensor(beams["select"][block[batch]])
        rotation = rot.reshape(-1, GROUP_SIZE, 3, 3)[batch].reshape(-1, 3, 3)
        proposed, initial_risk, remaining_risk = repair_group(
            x0[batch], x1[batch], rotation, block_beams, hit_beams, torch.as_tensor(hit[batch] >= 0, device="cuda"))
        repaired[batch] = proposed
        before.append(initial_risk.cpu().numpy())
        after.append(remaining_risk.cpu().numpy())
    if not before:
        raise ValueError("No protected conflict rays for the frozen E299 rank selection")
    raw = x1-x0
    directional = repaired-x0
    raw_norm = raw.flatten(1).norm(dim=1)
    norm = directional.flatten(1).norm(dim=1)
    keep = norm > 1e-7
    ratio = norm/raw_norm.clamp_min(1e-10)
    same_size = ratio[:, None, None] * raw
    # Match each group's normalized step norm, regardless of parameter direction.
    torch.testing.assert_close(same_size[keep].flatten(1).norm(dim=1), norm[keep], rtol=2e-5, atol=1e-7)
    nonzero = keep.cpu().numpy()
    chosen_vertices = members[nonzero].reshape(-1)
    args.output.mkdir(parents=True, exist_ok=False)
    maps = dict(free=str(args.reference.resolve()), window=str(args.candidate.resolve()),
                joint=str(args.joint.resolve()))
    write_times = {}
    for name, update in (("raw", raw), ("shrink", same_size), ("repair", directional)):
        write_start = perf_counter()
        if name == "raw":
            updated = parameters(ply_b)[chosen_vertices]
        else:
            updated = ((x0+update)[keep].reshape(-1, len(UNITS))*tensor(UNITS)).cpu().numpy()
        path = args.output / f"{name}.ply"
        write_map(ply_a, updated, chosen_vertices, path)
        maps[name] = str(path.resolve())
        write_times[name] = perf_counter()-write_start
    edited_s = perf_counter()-clock
    generation_s = perf_counter()-started
    write_json(args.output / "manifest.json", maps)
    report = dict(gaussians=len(labels), common_groups=int(nonzero.sum()), common_gaussians=len(chosen_vertices),
                  original_rank_groups=len(groups), witness_groups=len(active), hit_witness_groups=int((hit[active] >= 0).sum()),
                  reverted_groups=int((~nonzero).sum()),
                  before_witness_violation=int((np.concatenate(before)>2*WITNESS_EPS).sum()),
                  after_witness_violation=int((np.concatenate(after)>2*WITNESS_EPS).sum()),
                  raw_energy=float(raw_norm[keep].square().sum()), matched_energy=float(norm[keep].square().sum()),
                  selection_frames=frames, graph_s=graph_s, proposal_and_write_s=edited_s,
                  generation_wall_s=generation_s, write_s=write_times, candidate_index=index_report)
    print(report | {"selection_frames": {k: len(v) for k, v in frames.items()}}, flush=True)
    references = score_train(args.library, beams, args.reference, "free", None, None)
    report["audit"] = {
        name: score_train(args.library, beams, Path(path), name, references["select"], references["reserved"])
        for name, path in maps.items() if name != "free"
    }
    report["total_with_training_audit_s"] = perf_counter()-started
    write_json(args.output / "generation.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("packets", "rays", "reference", "candidate", "joint", "selections", "library", "output")
    for key in names:
        parser.add_argument(key, type=Path)
    parser.add_argument("--rays-per-frame", type=int, default=128)
    run(parser.parse_args())
