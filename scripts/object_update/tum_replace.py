"""Select disjoint same-surface replacements by the cost after optical refitting."""
import argparse
from itertools import chain
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from controlled import write
from rearrangement_tum import clock, load_cloud, models, observed, score_original, stack_for
from tum_coupling import training_stacks
from tum_surface_fit import axes, evaluate, normals, projected
from rearrangement_shift import pose
from tum_semantic_demo import raster


def candidate_edges(scene, labels, ref, known, data, names, views, k, protocol):
    ids = (ref & known & (labels > 0)).nonzero().flatten()
    basis, good = normals(scene, ids, data, names, views, k, protocol)
    ids, basis = ids[good], basis[good]
    x = scene['means'][ids]
    n = basis[:, :, 2]
    radius = scene['scales'][ids].amax(1)
    # Query in blocks. Restrict by identity before taking nearest neighbors.
    targets = []
    for start in range(0, len(ids), 1024):
        block = slice(start, start+1024)
        dist = torch.cdist(x[block], x)
        dist[labels[ids[block], None] != labels[ids][None]] = torch.inf
        targets.append(dist.topk(16, largest=False).indices)
    dest = torch.cat(targets)
    d = x[:, None]-x[dest]
    distance = d.norm(dim=2)
    reach = (radius[:, None]+radius[dest]).clamp(.006, .03)
    band = (.002+distance*.2).clamp_max(.005)
    valid = (ids[:, None] != ids[dest]) & (distance < reach) & (labels[ids[:, None]] == labels[ids[dest]])
    valid &= ((n[:, None]*n[dest]).sum(2).abs() > .9063)
    valid &= ((n[:, None]*d).sum(2).abs() < band) & ((n[dest]*d).sum(2).abs() < band)
    quality, choice = (distance/reach).masked_fill(~valid, torch.inf).topk(3, largest=False)
    a, b = torch.where(quality.isfinite())
    j = dest[a, choice[a, b]]
    return ids[a], ids[j], basis[j], len(ids)


def trial(scene, src, dst, basis, cameras, k):
    """Estimate and score a separate constrained fit on every directed edge."""
    mu, cov, proj, j, inside = projected(scene, dst, cameras, k)
    origin, original_cov, _, _, visible = projected(scene, src, cameras, k)
    # Sample BOTH ellipses so disjoint projections cannot look like easy fits.
    grid = torch.linspace(-2., 2., 5, device=mu.device)
    xy = torch.cartesian_prod(grid, grid).T
    sample = torch.cat([torch.linalg.cholesky(cov) @ xy,
                        torch.linalg.cholesky(original_cov) @ xy+(origin-mu)[..., None]], -1)
    def tau(delta, covariance, opacity):
        square = (delta*(torch.linalg.inv(covariance) @ delta)).sum(2)
        alpha = opacity[:, None, None]*(-.5*square).exp()
        return -torch.log1p(-alpha.clamp_max(.999))

    goal = tau(sample+(mu-origin)[..., None], original_cov, scene['opacities'][src])
    inv_x = torch.linalg.inv(cov) @ sample
    direction = (axes(scene, dst)*basis[:, :, 2:]).sum(1).abs()
    tangential = direction.topk(2, largest=False).indices
    scale_j = (proj.transpose(2, 3) @ inv_x).square()
    scale_j = scale_j.gather(2, tangential[:, None, :, None].expand(-1, len(cameras), -1, sample.shape[-1]))
    radius = scene['scales'][dst].sort(1).values[:, 1].clamp(.001, .01)
    tangent = basis[:, :, :2]*radius[:, None, None]
    move_j = (j @ tangent[:, None]).transpose(2, 3) @ inv_x
    opacity = scene['opacities'][dst]
    before = tau(sample, cov, opacity)
    jac = torch.cat([torch.ones_like(scale_j[:, :, :1]), scale_j, move_j], 2)
    weight = (visible | inside).float()
    jac *= before.expm1().clamp_max(20)[:, :, None]*inside[:, :, None, None]
    jac = jac.transpose(2, 3).reshape(len(dst), -1, 5)
    gram = jac.transpose(1, 2) @ jac
    rhs = jac.transpose(1, 2) @ (goal*weight[..., None]).reshape(len(dst), -1, 1)
    damping = gram.diagonal(dim1=-2, dim2=-1).mean(1).clamp_min(1)*.05
    gram += damping[:, None, None]*torch.eye(5, device=mu.device)
    delta = torch.linalg.solve(gram, rhs).squeeze(2)
    offset = delta[:, 3:]
    offset = offset*(.2/offset.norm(dim=1, keepdim=True).clamp_min(.2))
    offset = (tangent @ offset[..., None]).squeeze(-1)
    log_scale = torch.zeros_like(scene['scales'][dst]).scatter_(1, tangential, delta[:, 1:3].clamp(0, .15))
    new_opacity = torch.maximum(opacity, (opacity*delta[:, 0].clamp(0, .25).exp()).clamp_max(.999))
    params = dict(means=scene['means'][dst]+offset, scales=scene['scales'][dst]*log_scale.exp(),
                  opacities=new_opacity, quats=scene['quats'][dst])
    post_mu, post_cov, _, _, _ = projected(params, torch.arange(len(dst), device=mu.device), cameras, k)
    supplied = tau(sample+(mu-post_mu)[..., None], post_cov, new_opacity)-before
    base_loss = (goal.square()*weight[..., None]).sum((1, 2))
    error = ((goal-supplied).square()*weight[..., None]).sum((1, 2))
    ratio = error/base_loss.clamp_min(1e-8)
    change = (supplied.abs()*weight[..., None]).sum((1, 2))/((before*weight[..., None]).sum((1, 2))+.001)
    return ratio, change, params['means'], params['scales'], new_opacity


def evidence(stacks, ref, known, assignment):
    """Measure joint exposure, and collect eligible additive full-map contributions."""
    exposure = torch.zeros_like(ref, dtype=torch.float64)
    risk = torch.zeros_like(exposure)
    blocks = []
    for _, stack in stacks:
        z, anchor = stack.arrival(0)
        z0, _ = stack.arrival(0, ref)
        bg = (anchor < 0) | (assignment[anchor] == 0)
        g, r, t = stack.gaussian, stack.ray, -stack.log_trans.double()
        before = (stack.depth <= z0[r]) & bg[r]
        exposure.index_add_(0, g, t*before)
        # Include foreground slack to identify donors whose removal would break a hit.
        active = stack.depth <= (1.05*z)[r]
        total = t.new_zeros(z.shape).index_add_(0, r, t*active*ref[g])
        critical = (~bg[r]) & active & (total[r] > math.log(2.)) & (total[r]-t <= math.log(2.))
        risk.index_add_(0, g, critical.double())
        missing = ~bg & known[anchor] & (z0 > z*1.05)
        use = missing[r] & active & ~ref[g] & (stack.bits > 0)
        blocks.append((g[use], r[use], t[use], (math.log(2.)-total).clamp_min(1e-7)))
    return exposure, risk, blocks


def additions(blocks, ref, count):
    # Greedy count of repaired training hits, with partial deficit relief as tie-breaker.
    cols, rows, tau, deficits = [], [], [], []
    offset = 0
    for g, r, t, deficit in blocks:
        unique, index = r.unique_consecutive(return_inverse=True)
        cols.append(g)
        rows.append(index+offset)
        tau.append(t)
        deficits.append(deficit[unique])
        offset += len(unique)
    c, r, t, slack = (torch.cat(x) for x in (cols, rows, tau, deficits))
    selected = ref.clone()
    chosen = []
    for _ in range(count):
        left = slack[r]
        gain = ((t > left).double() + (t/left.clamp_min(1e-7)).clamp_max(1)*.1)*(left > 0)
        score = t.new_zeros(len(ref)).index_add_(0, c, gain)
        best = score.masked_fill(selected, -1).argmax()
        chosen.append(best)
        selected[best] = True
        slack.index_add_(0, r, -t*(c == best))
    return torch.stack(chosen)

def leakage(scene, ids, assignment, bits, cameras, k):
    """Estimate the projected fraction outside foreground on dense training renders."""
    # Sample an ellipse out to the alpha cutoff using the renderer's own conic.
    grid = torch.linspace(-1., 1., 13, device=ids.device)
    disk = torch.cartesian_prod(grid, grid)
    disk = disk[disk.square().sum(1) <= 1].T
    colors = (assignment > 0).float()[:, None].expand(-1, 3).contiguous()
    radius2 = (2*(255*scene['opacities'][ids]).log()).clamp_min(0)
    mass = (-.5*radius2[:, None]*disk.square().sum(0)).exp()
    score = torch.zeros_like(scene['opacities'])
    rng = np.random.default_rng(24600)
    offsets = scene['means'].new_zeros((sum(bits)+1, 3))
    for view in cameras:
        angle = rng.uniform(-np.pi, np.pi, len(bits))
        radius = rng.uniform(.2, .45, len(bits))
        offsets[bits, :2] = offsets.new_tensor(radius[:, None]*np.stack((np.cos(angle), np.sin(angle)), 1))
        for cloud in (scene, pose(scene, assignment, sum(bits), offsets)):
            image, _, meta = raster(cloud, view, k, 640, 480, None, colors=colors)
            a, b, c = meta['conics'][0, ids].unbind(-1)
            live = (meta['radii'][0, ids] > 0).all(-1)
            # Factor the quadratic form a*x² + 2b*x*y + c*y².
            a = a.clamp_min(1e-9)
            y = (radius2/(c-b*b/a).clamp_min(1e-9)).sqrt()[:, None]*disk[1]
            x = (radius2/a).sqrt()[:, None]*disk[0]-(b/a)[:, None]*y
            u, v = meta['means2d'][0, ids].unbind(-1)
            u, v = (x+u[:, None]).floor().long(), (y+v[:, None]).floor().long()
            inside = (u >= 0) & (u < 640) & (v >= 0) & (v < 480) & live[:, None]
            fg = image[..., 0].reshape(-1)[(v*640+u).clamp(0, 640*480-1)]
            leak = (mass*(inside & (fg <= .5))).sum(1)/mass.sum(1).clamp_min(1e-8)
            score[ids] += leak
    return score


def matching(src, dst, ratio, change, exposure, risk, count, leak=None, strict=False):
    # Simultaneous proposals must not change or remove each other's support.
    valid = torch.isfinite(ratio) & (ratio < 1.) & (change > 0)
    cost = (exposure[src]+exposure[dst]*change)*(1.+ratio) + risk[src]*ratio
    cost = cost + ratio + change
    if leak is not None:
        # Rank by foreground coverage and the magnitude of the fitted change.
        cost = (exposure[src]+exposure[dst]*change+leak[src]+leak[dst]*change)*(1.+ratio)
        cost += (risk[src]*ratio+ratio+change)*.01
        if strict:
            valid &= (leak[src]+leak[dst] == 0) & (exposure[src]+exposure[dst] == 0)
    order = cost.masked_fill(~valid, torch.inf).argsort()
    table = torch.stack((order, src[order], dst[order], valid[order].long()), 1).cpu().tolist()
    used, indices = set(), []
    for idx, i, j, ok in table:
        if not ok or len(indices) == count:
            break
        if i not in used and j not in used:
            used.update((i, j))
            indices.append(idx)
    return src.new_tensor(indices), int(valid.sum())


def pose_samples(scene, views, names, assignment, bits, rounds, seed=25100, base_shift=None):
    """Build shared world-to-camera and object poses for both full and fitted maps."""
    nominal = np.random.default_rng(23400)
    random = np.random.default_rng(seed)
    centers = scene['means'].new_zeros((sum(bits)+1, 3))
    centers[bits] = torch.stack([scene['means'][assignment == bit].mean(0) for bit in bits])
    samples = []
    for index, name in enumerate(names):
        azimuth = nominal.uniform(-np.pi, np.pi, len(bits))
        radius = nominal.uniform(.2, .45, len(bits))
        shift = np.column_stack((radius*np.cos(azimuth), radius*np.sin(azimuth), np.zeros(len(bits))))
        for draw in range(rounds):
            view = views[name].clone()
            rotation = Rotation.from_rotvec(np.deg2rad(random.uniform(-1., 1., 3))*np.sqrt(1./3))
            camera_rot = view.new_tensor(rotation.as_matrix())
            displacement = view.new_tensor(random.uniform(-.008, .008, 3)*np.sqrt(1./3))
            view[0, :3] = camera_rot @ view[0, :3]
            view[0, :3, 3] += displacement
            axes = random.uniform(-1., 1., (len(bits), 3))*np.sqrt(1./3)
            rotations = Rotation.from_rotvec(np.deg2rad(5.)*axes)
            matrices = centers.new_zeros((len(centers), 3, 3))
            quats = centers.new_zeros((len(centers), 4))
            matrices[bits] = view.new_tensor(rotations.as_matrix())
            quats[bits] = view.new_tensor(rotations.as_quat()[:, [3, 0, 1, 2]])
            offsets = torch.zeros_like(centers)
            displaced = shift if draw % 2 == 0 else np.zeros_like(shift)
            if base_shift is not None:
                displaced = base_shift
            offsets[bits] = view.new_tensor(displaced+random.uniform(-.015, .015, shift.shape)*np.sqrt(1./3))
            samples.append((view, (index+draw+5) % 16, offsets, (centers, matrices, quats)))
    return samples


def perturbed_stacks(scene, specs, assignment, bits, k, degree):
    for view, phase, offsets, rigid in specs:
        layout = pose(scene, assignment, sum(bits), offsets, rigid)
        yield phase, stack_for(layout, view, k, degree, phase, assignment)


def substitution_risk(debit, depth, row, index, pairs, start, end, slack):
    """Measure support mismatch and sensitivity to the replacement's depth order."""
    # The probe band is a ranking heuristic, not a guarantee under pose motion.
    # Include thickness just behind the cutoff to catch a footprint entering it.
    band = .008
    lower, upper = start[row], end[row]
    masks = torch.stack((
        depth <= upper+band,
        depth <= upper-band,
        depth <= upper,
        depth < lower-band,
        depth < lower,
        depth < lower+band,
    ), 1)
    thickness = debit.new_zeros((len(pairs), masks.shape[1])).index_add_(0, index, debit[:, None]*masks)
    coverage = thickness[:, 0].abs() / slack[:, 0].clamp_min(.05)
    late_order = (thickness[:, [0, 1]]-thickness[:, 2:3]).abs().amax(1)
    early_order = (thickness[:, [3, 5]]-thickness[:, 4:5]).abs().amax(1)
    order = late_order/slack[:, 0].clamp_min(.05) + early_order/slack[:, 1].clamp_min(.05)
    return torch.stack((coverage, order), 1)


def margins(stacks, replacements, ref, added, assignment, pair_id, size, count, predict_order=False):
    """Rank signed net optical costs on both sides of the E232 first-hit interval."""
    chunks = []
    offset = 0
    predicted = torch.zeros((size, 2), dtype=torch.double, device=ref.device)
    for (phase, old), (other, new) in zip(stacks, replacements, strict=True):
        assert phase == other
        truth, anchor = old.arrival(0)
        end, _ = old.arrival(0, ref)
        bg = (anchor >= 0) & (assignment[anchor] == 0) & end.isfinite()
        start = 2*truth-end
        # Use no addition credit on late crossings and all proposal mass
        # on early ones. The bound remains valid if fewer pairs survive.
        g, r, depth = old.gaussian, old.ray, old.depth
        tau = -old.log_trans.double()
        late = tau.new_zeros(len(end)).index_add_(0, r, tau*ref[g]*(depth <= end[r]))
        early = tau.new_zeros(len(end)).index_add_(0, r, tau*added[g]*(depth < start[r]))
        slack = torch.stack([late-math.log(2.), math.log(2.)-early], 1)
        lookup = g.new_full((640*480,), -1)
        lookup[old.pixel] = torch.arange(len(end), device=g.device)
        nr = lookup[new.pixel][new.ray]
        fringe = .008 if predict_order else 0.
        use = (pair_id[g] >= 0) & bg[r] & (depth <= end[r]+fringe)
        active = (nr >= 0) & bg[nr] & (new.depth <= end[nr]+fringe)
        row = torch.cat((r[use], nr[active]))
        col = torch.cat((pair_id[g[use]], new.gaussian[active]))
        z = torch.cat((depth[use], new.depth[active]))
        debit = torch.cat((tau[use], new.log_trans[active].double()))
        unique, index = (row*size+col).unique(return_inverse=True)
        step = torch.stack((debit*(z <= end[row]), -debit*(z < start[row])), 1)
        net = step.new_zeros((len(unique), 2)).index_add_(0, index, step)
        idx = unique//size
        # Only spend harmful contributions. Favorable effects cannot hide
        # conflicts between separate pairs.
        cost = net.clamp_min(0.)/(slack[idx]-1e-6).clamp_min(1e-10)
        if predict_order:
            probe = substitution_risk(debit, z, row, index, unique, start, end, slack[idx])
            predicted.index_add_(0, unique % size, probe)
        chunks.append((unique % size, idx+offset, cost))
        offset += len(end)
    col, row, cost = (torch.cat(x) for x in zip(*chunks))
    score = cost.new_zeros(size).index_add_(0, col, cost.sum(1))
    score += predicted.sum(1)
    veto = torch.zeros_like(score, dtype=torch.bool)
    veto[col[(cost >= 1).any(1)]] = True
    feasible = int((~veto).sum())
    order = (score+torch.arange(size, device=score.device)/size).argsort()
    rank = order.argsort()
    # Recheck the aggregate, rejecting the last active pair on conflicting rows.
    for _ in range(size+1):
        take = order[~veto[order]][:count]
        included = torch.zeros_like(veto)
        included[take] = True
        total = cost.new_zeros((offset, 2)).index_add_(0, row, cost*included[col, None])
        collision = ((total[row] >= 1) & (cost > 0)).any(1) & included[col]
        if not collision.any():
            return take, dict(shortlist=size, feasible=feasible, iterations=_+1,
                              worst_fraction=float(total.max()), constraint_rows=offset,
                              prediction_sum=predicted[take].sum(0).tolist())
        last = rank.new_full((offset,), -1)
        last.scatter_reduce_(0, row[collision], rank[col[collision]], reduce='amax')
        veto[order[last[last >= 0]]] = True
    raise RuntimeError('margin selection did not converge')


@torch.no_grad()
def main(root, out, count, phases, timing=False, dense=False, strict=False, margin=False,
         perturbations=0, predict_order=False, fixed_additions=None):
    start = clock()
    torch.set_num_threads(2)
    runs, data = root/'ObjectUpdate/runs', root/'datasets/tum/E226'
    info = json.loads((runs/'E230/summary.json').read_text())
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
    ref = torch.load(runs/'E232/masks.pt', map_location='cuda', weights_only=True)['adaptive']
    _, known = observed(scene, data, calib, views, k, degree, assignment, protocol)
    assert int(known.sum()) == info['sensor_confirmed']
    prep = clock()-start
    begin = clock()
    src, dst, basis, supported = candidate_edges(scene, labels, ref, known, data, calib, views, k, protocol)
    search = clock()-begin
    begin = clock()
    cameras = torch.cat([views[name] for name in calib[::7]])
    results = [trial(scene, src[s:s+2048], dst[s:s+2048], basis[s:s+2048], cameras, k)
               for s in range(0, len(src), 2048)]
    ratio, change, mu, scale, opacity = (torch.cat(x) for x in zip(*results))
    fit = clock()-begin
    print('pairs', supported, len(src), search, fit, flush=True)
    begin = clock()
    stacks = training_stacks(scene, views, k, degree, calib, assignment, bits, phases)
    if margin:
        stacks = list(stacks)
    exposure, risk, blocks = evidence(stacks, ref, known, assignment)
    leak = None
    if dense:
        leak = leakage(scene, torch.cat([src, dst]).unique(), assignment, bits, [views[n] for n in calib], k)
        print('dense', int((leak[src] == 0).sum()), int(((leak[src]+leak[dst]) == 0).sum()), flush=True)
    measure = clock()-begin
    begin = clock()
    chosen, useful = matching(src, dst, ratio, change, exposure, risk, len(src) if margin else count, leak, strict)
    print('matching', useful, len(chosen), flush=True)
    assert len(chosen) > 0
    if fixed_additions is None:
        new = additions(blocks, ref, min(count, len(chosen)))
    else:
        new = torch.load(runs/fixed_additions/'maps.pt', map_location='cuda', weights_only=True)['add']
        assert new.ndim == 1 and new.numel() == new.unique().numel() == count and (~ref[new]).all()
    extra = {}
    if margin:
        idx = dst[chosen]
        pair_id = torch.full_like(labels, -1)
        pair_id[src[chosen]] = pair_id[idx] = torch.arange(len(idx), device=idx.device)
        proposal = dict(means=mu[chosen], scales=scale[chosen], opacities=opacity[chosen],
                        quats=scene['quats'][idx], colors=scene['colors'][idx])
        replacements = training_stacks(proposal, views, k, degree, calib, assignment[idx], bits, phases)
        if perturbations:
            samples = pose_samples(scene, views, calib, assignment, bits, perturbations)
            stacks = chain(stacks, perturbed_stacks(scene, samples, assignment, bits, k, degree))
            replacements = chain(replacements, perturbed_stacks(proposal, samples, assignment[idx], bits, k, degree))
        upper = ref.clone()
        upper[new] = True
        active, extra = margins(stacks, replacements, ref, upper, assignment, pair_id, len(idx), count,
                                predict_order=predict_order)
        del stacks
        chosen = chosen[active]
        if fixed_additions is not None and len(chosen) != count:
            raise RuntimeError(f'Only {len(chosen)} of {count} matched exchanges are feasible')
        new = new[:len(chosen)]
    drop, receive = src[chosen], dst[chosen]
    keep = ref.clone()
    keep[drop] = False
    keep[new] = True
    assert int(keep.sum()) == int(ref.sum()) == 46388 and len(torch.cat([drop, receive]).unique()) == 2*len(drop)
    assert (labels[drop] == labels[receive]).all() and keep[receive].all() and (labels[new] > 0).all()
    joint = dict(scene)
    for key, val in [('means', mu), ('scales', scale), ('opacities', opacity)]:
        joint[key] = scene[key].clone()
        joint[key][receive] = val[chosen]
    variants = dict(unfitted=scene, joint=joint)
    if dense and not strict:
        guarded = dict(scene)
        strength = 1./(1.+exposure[receive]+leak[receive])
        for key in ('means', 'scales', 'opacities'):
            guarded[key] = scene[key].clone()
            mix = strength.to(scene[key]) if key == 'opacities' else strength[:, None].to(scene[key])
            guarded[key][receive] = torch.lerp(scene[key][receive], joint[key][receive], mix)
        variants = dict(joint=joint, guarded=guarded)
    selection = clock()-begin
    post = clock()-start
    changes = dict(eligible=supported, edges=len(src), donors=len(src.unique()), improved_edges=useful,
                   exchanges=len(chosen), median_residual=float(ratio[chosen].median()) if len(chosen) else None,
                   exposed_donors=int((exposure[drop] > 0).sum()), exposed_receivers=int((exposure[receive] > 0).sum()),
                   moved=int((scene['means'] != joint['means']).any(1).sum()),
                   scaled=int((scene['scales'] != joint['scales']).any(1).sum()),
                   opacity=int((scene['opacities'] != joint['opacities']).sum()))
    if dense and not strict:
        changes.update(median_strength=float(strength.median()),
                       zero_leak=int(((leak[drop]+leak[receive]) == 0).sum()))
    changes.update(extra)
    print('selected', changes, measure, selection, post, flush=True)
    report = dict(prepare_s=prep, search_s=search, fit_s=fit, evidence_s=measure, select_s=selection,
                  total_post_s=post, phases=phases, changes=changes, dense=dense, strict=strict, margin=margin,
                  perturbations=perturbations,
                  predict_order=predict_order, fixed_additions=fixed_additions,
                  calibration=calib, test=test, heldout=info['heldout'], original={}, edits={})
    if timing:
        return dict(report, triplets=torch.stack([drop, receive, new], 1).cpu().tolist())
    out.mkdir(parents=True, exist_ok=False)
    saved = {}
    for key, result in variants.items():
        saved[key] = {name: val[keep].cpu() for name, val in result.items()}
        assert all(torch.isfinite(val).all() for val in saved[key].values())
        assert all(torch.equal(val[labels == 0], scene[name][labels == 0]) for name, val in result.items())
    torch.save(dict(maps=saved, indices=keep.nonzero().flatten().cpu(), degree=degree,
                    drop=drop.cpu(), receive=receive.cpu(), add=new.cpu(), residual=ratio[chosen].cpu()),
               out/'maps.pt')
    # Frozen evaluation data are read only after the candidate maps are saved.
    prior = torch.load(runs/'E239/masks.pt', map_location='cuda', weights_only=True)
    assert torch.equal(prior['adaptive'], ref)
    original = {}
    for key, result in variants.items():
        original.update(score_original(result, data, test, views, k, degree, {key: keep}, protocol))
    print('original', original, flush=True)
    report['original'] = original
    frozen = json.loads((runs/'E242/summary.json').read_text())
    for mode in ('removed', 'E232', 'E233', 'fresh'):
        offsets = scene['means'].new_zeros((sum(bits)+1, 3))
        offsets[bits] = offsets.new_tensor(frozen[mode]['offsets'])
        begin = clock()
        rows = evaluate(scene, variants, ref, prior['extended'], assignment, known, info, offsets, mode,
                        views, k, degree, candidate_masks={name: keep for name in variants})
        write(out/f'{mode}.csv', rows)
        report['edits'][mode] = dict(wall_s=clock()-begin, offsets=frozen[mode]['offsets'])
        print(mode, report['edits'][mode]['wall_s'], flush=True)
    report['wall_s'] = clock()-start
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--count', type=int, default=352)
    parser.add_argument('--phases', type=int, default=1)
    parser.add_argument('--timing', type=int, default=0)
    parser.add_argument('--dense', action='store_true')
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--margin', action='store_true')
    parser.add_argument('--perturbations', type=int, choices=range(0, 5), default=0)
    parser.add_argument('--predict-order', action='store_true')
    parser.add_argument('--fixed-additions')
    args = parser.parse_args()
    if args.perturbations or args.predict_order or args.fixed_additions:
        args.margin = True
    if args.strict:
        args.dense = True
    if args.timing:
        start = clock()
        repeats = [main(args.root, args.output, args.count, args.phases, timing=True, dense=args.dense,
                        strict=args.strict, margin=args.margin, perturbations=args.perturbations,
                        predict_order=args.predict_order, fixed_additions=args.fixed_additions)
                   for _ in range(args.timing)]
        same = all(item['triplets'] == repeats[0]['triplets'] for item in repeats)
        for item in repeats:
            del item['triplets']
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'summary.json').write_text(json.dumps(dict(repeats=repeats, same=same,
            wall_s=clock()-start), indent=2, allow_nan=False)+'\n')
    else:
        main(args.root, args.output, args.count, args.phases, dense=args.dense, strict=args.strict,
             margin=args.margin, perturbations=args.perturbations, predict_order=args.predict_order,
             fixed_additions=args.fixed_additions)
