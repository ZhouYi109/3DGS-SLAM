"""Refit same-surface neighbors of E239 removals and audit signed first-hit errors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from controlled import write
from rearrangement_shift import pose
from rearrangement_tum import (clock, depth_png, load_cloud, models, observed, score_original,
                               stack_for)
from tum_coupling import training_stacks


def normals(scene, ids, data, calib, views, k, protocol):
    """Estimate unoriented normal consensus from cross-shaped depth stencils."""
    x = scene['means'][ids]
    xyz = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    moment = x.new_zeros((len(x), 3, 3))
    f = k[0, [0, 1], [0, 1]]
    c = k[0, :2, 2]
    offsets = x.new_tensor([[0, 0], [-4, 0], [4, 0], [0, -4], [0, 4]])
    near, far = protocol['depth_range']
    for name in calib:
        view = views[name][0]
        p = xyz @ view[:3].T
        z = p[:, 2]
        uv = (p[:, :2]/z[:, None].clamp_min(.01)*f+c).floor()[:, None]+offsets
        depth = depth_png(data/'replay_train_depth'/name, protocol['depth_scale'], x.device)
        u, v = uv.long().unbind(-1)
        d = depth[(v*640+u).clamp(0, len(depth)-1)]
        ok = ((u >= 0) & (u < 640) & (v >= 0) & (v < 480) & (d >= near) & (d <= far)).all(1)
        ok &= ((d[:, 0]-z).abs() < .025*z) & ((d-d[:, :1]).abs().amax(1) < .03*z)
        cam = torch.cat([(uv+.5-c)/f, torch.ones_like(d[..., None])], 2)*d[..., None]
        a, b = cam[:, 2]-cam[:, 1], cam[:, 4]-cam[:, 3]
        normal = F.normalize(torch.linalg.cross(a, b), dim=1) @ view[:3, :3]
        moment += normal[:, :, None]*normal[:, None, :]*ok[:, None, None]
    eig, vectors = torch.linalg.eigh(moment)
    support = eig.sum(1)
    valid = (support >= 2.99) & (eig[:, 2] > .80*support)
    return vectors, valid


def pairs(scene, ref, keep, labels, known, data, calib, views, k, protocol):
    ids = ((ref | keep) & (labels > 0)).nonzero().flatten()
    basis, valid = normals(scene, ids, data, calib, views, k, protocol)
    valid &= known[ids]
    donor = (ref[ids] & ~keep[ids] & valid).nonzero().flatten()
    dest = (keep[ids] & valid).nonzero().flatten()
    x, normal = scene['means'][ids], basis[:, :, 2]
    delta = x[donor, None]-x[dest][None]
    distance = delta.norm(dim=-1)
    radius = scene['scales'][ids].max(1).values
    reach = (radius[donor, None]+radius[dest][None]).clamp(.006, .03)
    same = labels[ids[donor], None] == labels[ids[dest]][None]
    same &= (normal[donor] @ normal[dest].T).abs() > .9063
    # Bidirectional point-to-plane distance rejects edges and parallel layers.
    band = (.002+distance*.20).clamp_max(.005)
    same &= ((normal[donor, None]*delta).sum(2).abs() < band)
    same &= ((normal[dest][None]*delta).sum(2).abs() < band) & (distance < reach)
    dist, index = (distance/reach).masked_fill(~same, torch.inf).topk(3, largest=False)
    weight = torch.exp(-4*dist.square())
    weight /= weight.sum(1, keepdim=True).clamp_min(1e-12)
    a, b = torch.where(weight > 0)
    assert len(a), 'no supported pairs'
    src = ids[donor[a]]
    local, slot = dest[index[a, b]].unique(return_inverse=True)
    dst = ids[local]
    assert (labels[src] == labels[dst[slot]]).all() and keep[dst].all()
    stats = dict(removed=int((ref & ~keep).sum()), reliable=len(donor),
                 matched=len(src.unique()), neighbors=len(dst), pairs=len(src))
    return src, dst, slot, weight[a, b], basis[local], stats


def axes(scene, ids):
    w, x, y, z = scene['quats'][ids].unbind(1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).view(-1, 3, 3)


def projected(scene, ids, cameras, k):
    """Pinhole first-order covariance with the same pixel filter as rendering."""
    rot = cameras[:, :3, :3]
    xyz = scene['means'][ids, None, :, None]
    cam = (rot[None] @ xyz).squeeze(-1)+cameras[None, :, :3, 3]
    f, center = k[0, [0, 1], [0, 1]], k[0, :2, 2]
    z = cam[:, :, 2:]
    uv = cam[:, :, :2]/z.clamp_min(.05)
    mu = uv*f+center
    inside = (z[..., 0] > .1) & (mu > 0).all(2) & (mu < f.new_tensor([640, 480])).all(2)
    j = (rot[None, :, :2]-uv[..., None]*rot[None, :, 2:])*f[:, None]/z[..., None].clamp_min(.05)
    proj = j @ (axes(scene, ids)*scene['scales'][ids, None])[:, None]
    cov = proj @ proj.transpose(-1, -2) + .3*torch.eye(2, device=f.device)
    return mu, cov, proj, j, inside


def fit(scene, pairs_, cameras, k):
    """Fit additive optical thickness using one damped five-variable solve per recipient."""
    src, dst, slot, weights, basis, _ = pairs_
    mu, cov, proj, j, inside = projected(scene, dst, cameras, k)
    src_mu, src_cov, _, _, visible = projected(scene, src, cameras, k)
    grid = torch.linspace(-2.5, 2.5, 7, device=mu.device)
    xy = torch.cartesian_prod(grid, grid)
    sample = torch.linalg.cholesky(cov) @ xy.T
    diff = sample[slot]+(mu[slot]-src_mu)[..., None]
    square = (diff*(torch.linalg.inv(src_cov) @ diff)).sum(2)
    missed = scene['opacities'][src, None, None]*(-.5*square).exp()
    tau = -torch.log1p(-missed.clamp_max(.999))*weights[:, None, None]*visible[..., None]
    target = tau.new_zeros((*mu.shape[:2], len(xy))).index_add_(0, slot, tau)
    inv_x = torch.linalg.inv(cov) @ sample
    direction = (axes(scene, dst)*basis[:, :, 2:]).sum(1).abs()
    tangential = direction.topk(2, largest=False).indices
    scale_j = (proj.transpose(2, 3) @ inv_x).square()
    scale_j = scale_j.gather(2, tangential[:, None, :, None].expand(-1, len(cameras), -1, len(xy)))
    radius = scene['scales'][dst].sort(1).values[:, 1].clamp(.001, .01)
    tangent = basis[:, :, :2]*radius[:, None, None]
    move_j = (j @ tangent[:, None]).transpose(2, 3) @ inv_x
    opacity = scene['opacities'][dst]
    alpha = opacity[:, None]*(-.5*xy.square().sum(1)).exp()
    jac = torch.cat([torch.ones_like(scale_j[:, :, :1]), scale_j, move_j], 2)
    jac *= (alpha/(1-alpha).clamp_min(.05))[:, None, None]*inside[:, :, None, None]
    jac = jac.transpose(2, 3).reshape(len(dst), -1, 5)
    gram = jac.transpose(1, 2) @ jac
    rhs = jac.transpose(1, 2) @ target.reshape(len(dst), -1, 1)
    damping = gram.diagonal(dim1=-2, dim2=-1).mean(1).clamp_min(1)*.05
    gram += damping[:, None, None]*torch.eye(5, device=mu.device)
    delta = torch.linalg.solve(gram, rhs).squeeze(2)
    op_only = rhs[:, 0, 0]/gram[:, 0, 0]
    result, stats = {}, {}
    for name in ('opacity', 'joint'):
        params = {key: scene[key].clone() for key in ('opacities', 'scales', 'means')}
        amp = (op_only if name == 'opacity' else delta[:, 0]).clamp(0, .25)
        params['opacities'][dst] = torch.maximum(opacity, (opacity*amp.exp()).clamp_max(.999))
        if name == 'joint':
            params['scales'][dst[:, None], tangential] *= delta[:, 1:3].clamp(0, .15).exp()
            offset = delta[:, 3:]
            offset = offset*(.2/offset.norm(dim=1, keepdim=True).clamp_min(.2))
            params['means'][dst] += (tangent @ offset[..., None]).squeeze(-1)
        result[name] = dict(scene, **params)
        movement = (params['means'][dst]-scene['means'][dst]).norm(dim=1)
        stats[name] = dict(moved=int((movement > 0).sum()), max_move_mm=float(movement.max()*1000),
                           scaled=int((params['scales'][dst] != scene['scales'][dst]).any(1).sum()),
                           opacity=int((params['opacities'][dst] != opacity).sum()))
    return result, stats

def protect(scene, fitted, dst, ref, keep, assignment, bits, calib, views, k, degree, phases):
    """Veto training background interference using both old and new footprint order."""
    veto = torch.zeros((2, len(keep)), dtype=torch.bool, device=keep.device)
    mutable = torch.zeros_like(keep)
    mutable[dst] = True
    def samples(cloud):
        return training_stacks(cloud, views, k, degree, calib, assignment, bits, phases)
    for (i, old), (j, new) in zip(samples(scene), samples(fitted), strict=True):
        assert i == j
        truth, anchor = old.arrival(0)
        base, _ = old.arrival(0, ref)
        target, _ = old.arrival(0, keep)
        pred, _ = new.arrival(0, keep)
        depth = base.new_full((640*480,), torch.inf)
        depth[new.pixel] = pred
        actual = depth[old.pixel]
        background = (anchor >= 0) & (assignment[anchor] == 0)
        bad = background & ((actual-truth).abs() > (target-truth).abs())
        risk = base.new_full((2, 640*480), -torch.inf)
        end = torch.maximum(target, actual)
        risk[0, old.pixel[bad]] = end[bad]
        risk[1, old.pixel[background]] = end[background]
        for stack in (old, new):
            active = mutable[stack.gaussian]
            col, row = stack.gaussian[active], stack.ray[active]
            touched = stack.depth[active] <= risk[:, stack.pixel[row]]
            for index in (0, 1):
                veto[index, col[touched[index]]] = True
    variants, stats = {}, {}
    for index, name in enumerate(('error_guard', 'prefix_guard')):
        accept = mutable & ~veto[index]
        result = dict(scene)
        for param in ('means', 'scales', 'opacities'):
            result[param] = scene[param].clone()
            result[param][accept] = fitted[param][accept]
        variants[name] = result
        stats[name] = dict(accepted=int(accept.sum()),
                           moved=int((result['means'] != scene['means']).any(1).sum()),
                           scaled=int((result['scales'] != scene['scales']).any(1).sum()),
                           opacity=int((result['opacities'] != scene['opacities']).sum()))
    return variants, stats


COLUMNS = ('rays', 'ref_hits', 'e239_hits', 'hits', 'gained', 'lost', 'worse', 'later',
           'early_worse', 'repaired', 'new_worse', 'lost_vs_e239', 'missing', 'max_excess_mm')


def evaluate(scene, variants, ref, keep, assignment, known, info, offsets, mode, views, k, degree,
             candidate_masks=None, pose_overrides=None, compare_method=None):
    states = info['heldout']
    removed = mode == 'removed'
    clouds = dict(full=scene, **variants)
    methods = list(variants)
    columns = COLUMNS
    if compare_method is not None:
        methods.remove(compare_method)
        methods.insert(0, compare_method)
        columns = COLUMNS[:-1] + ('new_against_control', 'repaired_against_control', COLUMNS[-1])
    if pose_overrides is None:
        layouts = {state: {key: pose(cloud, assignment, state, offsets)
                           for key, cloud in clouds.items()} for state in states}
    rows, values = [], []
    for i, frame in enumerate(info['test']):
        view, phase = views[frame], i % 16
        if pose_overrides is not None:
            view, phase, shifted, rigid = pose_overrides[i]
            layouts = {state: {key: pose(cloud, assignment, state, shifted, rigid)
                               for key, cloud in clouds.items()} for state in states}
        for state in states:
            if not removed or state == states[0]:
                stacks = {key: stack_for(cloud, view, k, degree, phase, assignment)
                          for key, cloud in layouts[state].items()}
            stack = stacks['full']
            hide = state if removed else 0
            truth, anchor = stack.arrival(hide)
            baseline, _ = stack.arrival(hide, ref)
            source, _ = stack.arrival(hide, keep)
            valid = (anchor >= 0) & known[anchor]
            bg = assignment[anchor] == 0
            regions = dict(background=valid & bg, unconfirmed=(anchor >= 0) & ~known[anchor] & bg)
            if not removed:
                regions['foreground'] = valid & ((assignment[anchor] & state) != 0)
            error0, error1 = (baseline-truth).abs(), (source-truth).abs()
            hit0, hit1 = error0/truth <= .05, error1/truth <= .05
            for key in methods:
                new = stacks[key]
                predicted, _ = new.arrival(hide, keep if candidate_masks is None else candidate_masks[key])
                # Pixel support and depth ordering may change after refitting.
                dense = predicted.new_full((640*480,), torch.inf)
                dense[new.pixel] = predicted
                pred = dense[stack.pixel]
                err = (pred-truth).abs()
                hit = err/truth <= .05
                worse, issue = err > error0, error1 > error0
                flags = torch.stack((torch.ones_like(valid), hit0, hit1, hit, hit & ~hit0, hit0 & ~hit,
                                     worse, pred > baseline, worse & (pred < truth), issue & ~worse,
                                     ~issue & worse, hit1 & ~hit, ~torch.isfinite(pred)))
                if compare_method is not None:
                    if key == compare_method:
                        control_worse = worse
                    flags = torch.cat((flags, torch.stack((worse & ~control_worse, control_worse & ~worse))))
                masks = torch.stack(list(regions.values()))
                counts = masks.float() @ flags.float().T
                maximum = torch.where(masks & worse & torch.isfinite(pred), err-error0, 0.).amax(1)
                values.append(torch.cat([counts, maximum[:, None]*1000], 1))
                rows.extend(dict(frame=frame, layout=state, method=key, region=r) for r in regions)
    for row, val in zip(rows, torch.cat(values).tolist(), strict=True):
        row.update(zip(columns, [*map(int, val[:-1]), val[-1]]))
    return rows


@torch.no_grad()
def main(root, out, guard):
    start = clock()
    torch.set_num_threads(2)
    runs, data = root/'ObjectUpdate/runs', root/'datasets/tum/E226'
    info = json.loads((runs/'E239/summary.json').read_text())
    protocol = json.loads((data/'protocol.json').read_text())
    calib, test = info['calibration'], info['test']
    train = (data/'train.txt').read_text().splitlines()
    assert calib == train[::6] and test == (data/'test.txt').read_text().splitlines()
    assert not set(train).intersection(test)
    scene, degree = load_cloud(root/'FastGS/runs/E226/point_cloud/iteration_30000/point_cloud.ply')
    _, _, k, views = models(data)
    labels = torch.as_tensor(np.load(runs/'E230/labels.npy'), dtype=torch.long, device='cuda')
    bits = [1 << i for i in range(int(labels.max()))]
    assignment = labels.new_tensor([0, *bits])[labels]
    prior = torch.load(runs/'E239/masks.pt', map_location='cuda', weights_only=True)
    ref, keep = prior['adaptive'], prior['extended']
    assert int(keep.sum()) == int(ref.sum()) == 46388 and torch.equal(keep[labels == 0], ref[labels == 0])
    _, known = observed(scene, data, calib, views, k, degree, assignment, protocol)
    prepare = clock()-start
    begin = clock()
    local = pairs(scene, ref, keep, labels, known, data, calib, views, k, protocol)
    search = clock()-begin
    print('surface', local[-1], search, flush=True)
    begin = clock()
    variants, changes = fit(scene, local, torch.cat([views[name] for name in calib]), k)
    fit_s = clock()-begin
    print('fit', fit_s, changes, flush=True)
    gate_s = 0.
    if guard:
        begin = clock()
        variants, changes = protect(scene, variants['joint'], local[1], ref, keep, assignment,
                                    bits, calib, views, k, degree, guard)
        gate_s = clock()-begin
        print('gate', gate_s, changes, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    saved = {}
    for key, result in variants.items():
        saved[key] = {name: val[keep].cpu() for name, val in result.items()}
        assert all(torch.isfinite(val).all() for val in saved[key].values())
        assert all(torch.equal(val[labels == 0], scene[name][labels == 0]) for name, val in result.items())
    torch.save(dict(maps=saved, indices=keep.nonzero().flatten().cpu(), degree=degree), out/'maps.pt')
    original = {}
    for key, result in variants.items():
        original.update(score_original(result, data, test, views, k, degree, {key: keep}, protocol))
    print('original', original, flush=True)
    report = dict(prepare_s=prepare, search_s=search, fit_s=fit_s, gate_s=gate_s,
                  guard=guard, neighbors=local[-1], changes=changes,
                  calibration=calib, test=test, heldout=info['heldout'], original=original, edits={})
    frozen = json.loads((runs/'E242/summary.json').read_text())
    for mode in ('removed', 'E232', 'E233', 'fresh'):
        offsets = scene['means'].new_zeros((sum(bits)+1, 3))
        offsets[bits] = offsets.new_tensor(frozen[mode]['offsets'])
        begin = clock()
        rows = evaluate(scene, variants, ref, keep, assignment, known, info, offsets, mode, views, k, degree)
        write(out/f'{mode}.csv', rows)
        report['edits'][mode] = dict(wall_s=clock()-begin, offsets=frozen[mode]['offsets'])
        print(mode, report['edits'][mode]['wall_s'], flush=True)
    report['wall_s'] = clock()-start
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--guard', type=int, choices=range(1, 17), default=0)
    args = parser.parse_args()
    main(args.root, args.output, args.guard)
