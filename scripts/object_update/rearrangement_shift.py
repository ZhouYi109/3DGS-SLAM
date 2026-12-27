"""Test frozen maps after held-out rigid object movements."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from controlled import write
from exposure_test import read
from rearrangement_witness import (
    clock, from_view, geometry_rows, select_instances, stationary_depth_images, summarize, survey,
)


def camera_basis(views, calib):
    centers = torch.cat([-views[n][0, :3, 3][None]@views[n][0, :3, :3] for n in calib]).cpu().numpy()
    return np.linalg.svd(centers-centers.mean(0), full_matrices=False)[2]


def shifts(views, calib, count, seed=21000):
    """Draw 3-D translations in the dominant plane of the training camera path."""
    basis = camera_basis(views, calib)
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi, count)
    size = rng.uniform(.65, 1.75, count)
    return size[:, None]*(np.column_stack((np.cos(angle), np.sin(angle)))@basis[:2])


def pose(scene, assignment, state, bit_shift, rigid=None):
    layout = (assignment & state) > 0
    if rigid is None:
        return dict(scene, means=scene['means'] + bit_shift[assignment]*layout[:, None])
    centers, matrices, quaternions = rigid
    ids = assignment[layout]
    means, quats = scene['means'].clone(), scene['quats'].clone()
    relative = means[layout]-centers[ids]
    means[layout] = centers[ids]+bit_shift[ids]+torch.bmm(matrices[ids], relative[..., None]).squeeze(-1)
    w, v = quaternions[ids, :1], quaternions[ids, 1:]
    s, u = quats[layout, :1], quats[layout, 1:]
    quats[layout] = torch.cat((w*s-(v*u).sum(-1, keepdim=True), w*u+s*v+torch.linalg.cross(v, u)), -1)
    return dict(scene, means=means, quats=quats)


def depth_image(stack):
    depth, _ = stack.arrival(0)
    result = depth.new_full((640*400,), float('inf'))
    result[stack.pixel] = depth
    return result


def shifted_test(scene, views, k, test, assignment, bits, states, known, masks, bit_shift, certify=False, rigid=None):
    poses = {state: pose(scene, assignment, state, bit_shift, rigid) for state in (*bits, *states)}
    rows = []
    for i, name in enumerate(test):
        view = views[name]
        phase = i%16
        original_stack = from_view(scene, view, k, phase, assignment)
        original = depth_image(original_stack)
        bounds = stationary_depth_images(original_stack, bits, masks) if certify else None
        del original_stack
        singles = {b: depth_image(from_view(poses[b], view, k, phase, assignment)) for b in bits}
        for state in states:
            stack = from_view(poses[state], view, k, phase, assignment)
            ref, anchor = stack.arrival(0)
            gap = torch.maximum(ref*.05, ref.new_full((), .15))
            roi = (anchor >= 0) & (assignment[anchor] == 0) & known[anchor] & (original[stack.pixel] < ref-gap)
            if not roi.any():
                continue
            single_reference = torch.stack([((depth[stack.pixel]-ref).abs() <= gap)
                                            for depth in singles.values()]).any(0)
            rows.extend(geometry_rows(stack, state, 0, name, ref, roi, roi & ~single_reference, masks, bounds))
        if (i+1)%40 == 0:
            print('held-out cameras', i+1, len(rows), flush=True)
    return rows


@torch.no_grad()
def main(root, source, out, seed=21000, certify=False, yaw_degrees=0.):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    begin = clock()
    frozen = torch.load(source/'plans.pt', map_location='cuda', weights_only=True)
    scene, ids, views, k, train, test, _ = read(root)
    labels, bits, assignment = select_instances(ids, scene['means'])
    calib = frozen['calibration']
    assert labels == frozen['instances'] and test == frozen['test'] and set(calib).issubset(train)
    _, known, _ = survey(scene, calib, views, k, bits, assignment)
    offsets = shifts(views, calib, len(bits), seed)
    bit_shift = scene['means'].new_zeros((1 << len(bits), 3))
    bit_shift[bits] = bit_shift.new_tensor(offsets)
    rigid, angles = None, None
    if yaw_degrees:
        random = np.random.default_rng(seed+1)
        angles = random.uniform(.5, 1., len(bits))*yaw_degrees*random.choice([-1, 1], len(bits))
        rotations = Rotation.from_rotvec(np.deg2rad(angles)[:, None]*camera_basis(views, calib)[2])
        centers = torch.zeros_like(bit_shift)
        centers[bits] = torch.stack([scene['means'][assignment == bit].median(0).values for bit in bits])
        matrices = bit_shift.new_zeros((len(bit_shift), 3, 3))
        quaternions = bit_shift.new_zeros((len(bit_shift), 4))
        matrices[bits] = bit_shift.new_tensor(rotations.as_matrix())
        quaternions[bits] = bit_shift.new_tensor(rotations.as_quat()[:, [3, 0, 1, 2]])
        rigid = centers, matrices, quaternions
    states = frozen['heldout_states']
    start = clock()
    masks = frozen['masks']
    rows = shifted_test(scene, views, k, test, assignment, bits, states, known, masks, bit_shift, certify, rigid)
    test_s = clock()-start
    write(out/'geometry.csv', rows)
    info = dict(source=str(source), labels=labels, offsets=offsets.tolist(), seed=seed, heldout=states,
                yaw_degrees=angles.tolist() if angles is not None else None,
                geometry=summarize(rows, masks), test_names=test, test_s=test_s, wall_s=clock()-begin)
    (out/'summary.json').write_text(json.dumps(info, indent=2, allow_nan=False))
    print('shifted', test_s, info['wall_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=21000)
    parser.add_argument('--certify', action='store_true')
    parser.add_argument('--yaw-degrees', type=float, default=0.)
    args = parser.parse_args()
    main(args.root, args.source, args.output, args.seed, args.certify, args.yaw_degrees)
