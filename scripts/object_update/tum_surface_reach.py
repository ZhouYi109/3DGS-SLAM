"""Frozen-ray attribution for E239 regressions. No fit or selection uses these rays."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from controlled import write
from rearrangement_shift import pose
from rearrangement_tum import clock, load_cloud, models, observed, stack_for
from tum_surface_fit import pairs


def envelope(layout, ids, view, k, pixel, end, hidden):
    """Loose pinhole footprint bound allowing all axes to grow and 2.1 mm 3-D motion."""
    # Relax tangent-only motion to a ball. Use the largest scale and bound
    # the norm of the projection Jacobian at any point in that ball.
    x = layout['means'][ids].double() @ view[0, :3, :3].double().T + view[0, :3, 3].double()
    f, center = k[0, [0, 1], [0, 1]].double(), k[0, :2, 2].double()
    travel = .0021
    zmin = (x[:, 2]-travel).clamp_min(.001)
    xy = x[:, :2]/x[:, 2:].clamp_min(.001)
    mu = xy*f+center
    angle = (x[:, :2].norm(dim=1)+travel)/zmin
    jac = 1.001*f.max()*(1+angle.square()).sqrt()/zmin
    var = .301+(jac*layout['scales'][ids].amax(1).double()*math.exp(.151)).square()
    uv = torch.stack([pixel % 640, pixel//640], 1).double()+.5
    distance = (uv[:, None]-mu[None]).norm(dim=2)
    nearest = (distance-travel*jac-.01).clamp_min(0.)
    alpha = torch.exp(-.5*nearest.square()/var)
    # Also relax opacity to one. Ignore the tile cutoff, but retain the
    # 1/255 alpha cutoff with a conservative numerical margin.
    alpha[:, x[:, 2] < .01] = 1.
    live = ~hidden[None] & (zmin[None] <= end[:, None]+1e-5) & (alpha >= 1/256)
    return (-torch.log1p(-alpha.clamp_max(.99999))*live).sum(1)


@torch.no_grad()
def main(root, out):
    start = clock()
    torch.set_num_threads(2)
    runs, data = root/'ObjectUpdate/runs', root/'datasets/tum/E226'
    info = json.loads((runs/'E239/summary.json').read_text())
    frozen = json.loads((runs/'E242/summary.json').read_text())
    protocol = json.loads((data/'protocol.json').read_text())
    calib = info['calibration']
    scene, degree = load_cloud(root/'FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply')
    _, _, k, views = models(data)
    labels = torch.as_tensor(np.load(runs/'E230/labels.npy'), dtype=torch.long, device='cuda')
    bits = [1 << i for i in range(int(labels.max()))]
    assignment = labels.new_tensor([0, *bits])[labels]
    prior = torch.load(runs/'E239/masks.pt', map_location='cuda', weights_only=True)
    ref, keep = prior['adaptive'], prior['extended']
    _, known = observed(scene, data, calib, views, k, degree, assignment, protocol)
    src, dst, _, _, _, stats = pairs(scene, ref, keep, labels, known, data, calib, views, k, protocol)
    assert stats == json.loads((runs/'E243/summary.json').read_text())['neighbors']
    matched = torch.zeros_like(keep)
    matched[src] = True
    fixed = keep.clone()
    fixed[dst] = False
    report = dict(neighbors=stats, prepare_s=clock()-start, edits={})
    out.mkdir(parents=True, exist_ok=False)
    for mode in ('removed', 'E232', 'E233', 'fresh'):
        rows = []
        begin = clock()
        offsets = scene['means'].new_zeros((sum(bits)+1, 3))
        offsets[bits] = offsets.new_tensor(frozen[mode]['offsets'])
        layouts = {s: pose(scene, assignment, s, offsets) for s in info['heldout']}
        for i, name in enumerate(info['test']):
            for state in info['heldout']:
                hide = state if mode == 'removed' else 0
                layout = layouts[state]
                if not hide or state == info['heldout'][0]:
                    stack = stack_for(layout, views[name], k, degree, i % 16, assignment)
                truth, anchor = stack.arrival(hide)
                base, _ = stack.arrival(hide, ref)
                source, _ = stack.arrival(hide, keep)
                bad = (anchor >= 0) & known[anchor] & (assignment[anchor] == 0) & (source > base)
                if not bad.any():
                    continue
                restored, _ = stack.arrival(hide, keep | matched)
                check, _ = stack.arrival(hide, ref | keep)
                assert (check[bad] <= base[bad]).all()
                pixel = stack.pixel[bad]
                potential = envelope(layout, dst, views[name], k, pixel, base[bad], (assignment[dst] & hide) > 0)
                use = bad[stack.ray] & ((stack.bits & hide) == 0) & (stack.depth <= base[stack.ray])
                col, row = stack.gaussian[use], stack.ray[use]
                def total(mask):
                    return potential.new_zeros(len(base)).index_add_(
                        0, row, -stack.log_trans[use].double()*mask[col])[bad]
                locked, current = total(fixed), total(keep)
                credit = total(matched)
                assert ((locked+potential) >= current-1e-5).all()
                result = torch.stack([pixel, (restored[bad] <= base[bad]), credit,
                                      potential, locked+potential < math.log(2.)-1e-5,
                                      (source[bad]-base[bad])*1000], 1)
                for p, recovered, delta, upper, short, mm in result.tolist():
                    rows.append(dict(frame=name, layout=state, pixel=int(p), exact_recovery=int(recovered),
                                     matched_tau=delta, max_tau=upper, insufficient=int(short), delay_mm=mm))
        assert len(rows) == frozen[mode]['results']['E239']['later']
        write(out/f'{mode}.csv', rows)
        report['edits'][mode] = dict(rays=len(rows), recovered=sum(r['exact_recovery'] for r in rows),
            no_matched=sum(r['matched_tau'] == 0 for r in rows),
            outside=sum(r['max_tau'] == 0 for r in rows),
            insufficient=sum(r['insufficient'] for r in rows), wall_s=clock()-begin)
        print(mode, report['edits'][mode], flush=True)
    report['wall_s'] = clock()-start
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
