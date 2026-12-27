"""Test the frozen removal-trained maps after rigid translations to held-out positions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from controlled import write
from exposure_test import read
from rearrangement_witness import (
    clock, from_view, geometry_rows, select_instances, summarize, survey,
)


def shifts(views, calib, count):
    """Draw 3-D translations in the dominant plane of the training camera path."""
    centers = torch.cat([-views[n][0, :3, 3][None]@views[n][0, :3, :3] for n in calib]).cpu().numpy()
    _, _, basis = np.linalg.svd(centers-centers.mean(0), full_matrices=False)
    rng = np.random.default_rng(21000)
    angle = rng.uniform(-np.pi, np.pi, count)
    size = rng.uniform(.65, 1.75, count)
    return size[:, None]*(np.column_stack((np.cos(angle), np.sin(angle)))@basis[:2])


def pose(scene, assignment, state, bit_shift):
    layout = (assignment & state) > 0
    return dict(scene, means=scene['means'] + bit_shift[assignment]*layout[:, None])


def depth_image(stack):
    depth, _ = stack.arrival(0)
    result = depth.new_full((640*400,), float('inf'))
    result[stack.pixel] = depth
    return result


def shifted_test(scene, views, k, test, assignment, bits, states, known, masks, bit_shift):
    poses = {state: pose(scene, assignment, state, bit_shift) for state in (*bits, *states)}
    rows = []
    for i, name in enumerate(test):
        view = views[name]
        phase = i%16
        original = depth_image(from_view(scene, view, k, phase, assignment))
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
            rows.extend(geometry_rows(stack, state, 0, name, ref, roi, roi & ~single_reference, masks))
        if (i+1)%40 == 0:
            print('held-out cameras', i+1, len(rows), flush=True)
    return rows


@torch.no_grad()
def main(root, source, out):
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
    offsets = shifts(views, calib, len(bits))
    bit_shift = scene['means'].new_zeros((1 << len(bits), 3))
    bit_shift[bits] = bit_shift.new_tensor(offsets)
    states = frozen['heldout_states']
    start = clock()
    masks = frozen['masks']
    rows = shifted_test(scene, views, k, test, assignment, bits, states, known, masks, bit_shift)
    test_s = clock()-start
    write(out/'geometry.csv', rows)
    info = dict(source=str(source), labels=labels, offsets=offsets.tolist(), heldout=states,
                geometry=summarize(rows, masks), test_names=test, test_s=test_s, wall_s=clock()-begin)
    (out/'summary.json').write_text(json.dumps(info, indent=2, allow_nan=False))
    print('shifted', test_s, info['wall_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.root, args.source, args.output)
