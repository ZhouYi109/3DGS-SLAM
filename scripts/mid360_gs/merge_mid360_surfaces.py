"""Fit actual two-to-one Gaussian replacements on independently observed LiDAR surfaces."""
import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import logit
import torch
from torch.nn import functional as F

from score_mid360_lidar import read_split, write_json
from score_tum_rgbd import load_cloud, tensor
from train_mid360_ray_window import SUPPORT, CandidateBoxes, matrix_from_scene, pair_optical_thickness, read_rays


RADIUS = .16
PLANE_DISTANCE = .025
NORMAL_AGREEMENT = math.cos(math.radians(20.))
RAY_HIT = .02


def acquire(data, directory):
    names, test = read_split(data)
    if (len(names), len(test)) != (1157, 166):
        raise ValueError("Expected the original MID360 train/test split")
    splits = [[], []]
    sampled = [[], []]
    used = [[], []]
    rng = np.random.default_rng(301)
    for i, name in enumerate(names):
        path = directory / (name + ".npz")
        with np.load(path) as arrays:
            points = arrays["endpoint"]
        fold = i//12 % 2
        splits[fold].append(points)
        used[fold].append(name)
        rays = read_rays(path)
        take = rng.choice(len(rays), min(192, len(rays)), replace=False)
        sampled[fold].append(rays[take])
    clouds = [(np.concatenate(rows), np.repeat(np.arange(len(rows)), list(map(len, rows))))
              for rows in splits]
    return clouds, [np.concatenate(rows) for rows in sampled], used


def estimate_planes(centers, points, scan_ids):
    tree = cKDTree(points)
    output = []
    for start in range(0, len(centers), 8192):
        center = centers[start:start+8192]
        distances, ids = tree.query(center, k=24, distance_upper_bound=RADIUS, workers=6)
        valid = np.isfinite(distances)
        safe = np.minimum(ids, len(points)-1)
        count = valid.sum(1)
        patch = points[safe]
        origin = (patch*valid[..., None]).sum(1)/count.clip(1)[:, None]
        delta = (patch-origin[:, None])*valid[..., None]
        variances, basis = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta/count.clip(1)[:, None, None])
        normal = basis[:, :, 0]
        ids = np.sort(np.where(valid, scan_ids[safe], -1), axis=1)
        scans = (ids[:, 0] >= 0).astype(int) + ((ids[:, 1:] >= 0) & (ids[:, 1:] != ids[:, :-1])).sum(1)
        gap = np.abs(np.einsum("ij,ij->i", center-origin, normal))
        good = ((count >= 8) & (scans >= 3) & (gap <= .04) & (variances[:, 1] >= .012**2)
                & (variances[:, 0] <= np.minimum(.018**2, .18*variances[:, 1])))
        output.append((origin, normal, variances[:, 0].clip(0), good))
    return tuple(np.concatenate(values) for values in zip(*output, strict=True))


def aligned(n, m):
    return np.abs(np.einsum("ij,ij->i", n, m)) >= NORMAL_AGREEMENT


def plane_gap(o, n, p, m):
    d = p-o
    return np.maximum(np.abs(np.einsum("ij,ij->i", d, n)), np.abs(np.einsum("ij,ij->i", d, m)))


def propose(centers, scales, colors, folds):
    a, b = (estimate_planes(centers, *fold) for fold in folds)
    p, n, rough, ok = a
    q, m, check_rough, check_ok = b
    supported = ok & check_ok & aligned(n, m) & (plane_gap(p,n,q,m) <= PLANE_DISTANCE)
    ids = np.flatnonzero(supported)
    if len(ids) < 2:
        raise ValueError("No independently supported Gaussian pairs")
    tree = cKDTree(centers[ids])
    distance, nearby = tree.query(centers[ids], k=min(9, len(ids)), distance_upper_bound=.13, workers=6)
    valid = np.isfinite(distance[:, 1:])
    i = np.broadcast_to(ids[:, None], valid.shape)[valid]
    j = ids[nearby[:, 1:][valid]]
    edges = np.unique(np.sort(np.column_stack((i, j)), axis=1), axis=0)
    i, j = edges.T
    gap = np.linalg.norm(centers[i]-centers[j], axis=1)
    overlap = 1.25*(scales[i].max(1)+scales[j].max(1))
    dc_gap = np.linalg.norm(colors[i,0]-colors[j,0], axis=1)*.28209479177387814
    valid = ((gap <= overlap) & (gap >= 1e-6) & (dc_gap <= .18)
             & aligned(n[i], n[j]) & aligned(m[i], m[j])
             & (plane_gap(p[i], n[i], p[j], n[j]) <= PLANE_DISTANCE)
             & (plane_gap(q[i], m[i], q[j], m[j]) <= PLANE_DISTANCE))
    cost = gap[valid] / overlap[valid] + dc_gap[valid]
    order = edges[valid][np.argsort(cost, kind="stable")]
    used = np.zeros(len(centers), dtype=bool)
    selected = []
    for left, right in order:
        if not (used[left] or used[right]):
            selected.append((left, right))
            used[[left, right]] = True
    if not selected:
        raise ValueError("No disjoint Gaussian pair on a confirmed surface")
    pairs = np.asarray(selected)
    left, right = pairs.T
    normal = n[left] + np.where((n[left]*n[right]).sum(1)[:, None] >= 0, n[right], -n[right])
    normal /= np.linalg.norm(normal,axis=1,keepdims=True)
    origin = .5*(p[left]+p[right])
    thickness = np.sqrt((rough[left]+rough[right]+check_rough[left]+check_rough[right])/4).clip(.004,.018)
    return pairs, origin, normal, thickness, dict(
        planar_centers_a=int(ok.sum()), planar_centers_b=int(check_ok.sum()),
        centers_supported_both=len(ids), neighbor_edges=len(edges), edges_on_same_surface=int(valid.sum()),
        disjoint_same_surface=len(pairs))


def safe_rotation(mat):
    mat = mat.copy()
    mat[:, :, 2] *= np.linalg.det(mat)[:, None]
    return mat


def covariance_axes(cov):
    values, mat = np.linalg.eigh(cov)
    return safe_rotation(mat[:, :, ::-1]), np.sqrt(values[:, ::-1].clip(1e-6))


def tangent_fit(cov, normal):
    seed = np.eye(3)[np.abs(normal).argmin(1)]
    right = np.cross(seed, normal)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    frame = np.stack((right, np.cross(normal,right)), axis=2)
    values, rot = np.linalg.eigh(frame.transpose(0,2,1) @ cov @ frame)
    tangent = frame @ rot[:, :, ::-1]
    plane = np.stack((tangent[:,:,0], tangent[:,:,1], np.cross(tangent[:,:,0],tangent[:,:,1])), axis=2)
    return plane, np.sqrt(values[:,::-1].clip(1e-6))


def initialize(xyz, axes, scales, alpha, colors, groups, origin, normal, thickness):
    cov = (axes*scales[:,None,:]) @ (axes*scales[:,None,:]).transpose(0,2,1)
    area = np.prod(np.sort(scales, axis=1)[:,1:], axis=1)
    weights = (alpha*area)[groups].clip(1e-15)
    weights /= weights.sum(1)[:,None]
    shape = xyz[groups]
    center = (weights[:,:,None]*shape).sum(1)
    delta = shape-center[:, None]
    moment = (weights[:,:,None,None]*(cov[groups]+delta[:,:,:,None]*delta[:,:,None,:])).sum(1)
    combined_alpha = (1-np.prod(1-alpha[groups],axis=1)).clip(.001,.998)
    color = (weights[:,:,None,None]*colors[groups]).sum(1)
    moment_r, moment_s = covariance_axes(moment)
    anchor = groups[np.arange(len(groups)),weights.argmax(1)]
    anchor_c = xyz[anchor]

    def move_to_plane(x):
        return x - ((x-origin)*normal).sum(1)[:,None]*normal

    plane_r, plane_s = tangent_fit(cov[anchor], normal)
    anchor_t = np.sqrt(np.einsum("ni,nij,nj->n",normal,cov[anchor],normal)).clip(.001,.008)
    projected_r, projected_s = tangent_fit(moment, normal)
    return {
        "prune": (anchor_c,scales[anchor],axes[anchor],alpha[anchor]),
        "moment": (center,moment_s,moment_r,combined_alpha),
        "plane": (move_to_plane(anchor_c),np.column_stack((plane_s,anchor_t)),plane_r,combined_alpha),
        "projected": (move_to_plane(center),np.column_stack((projected_s,thickness)),projected_r,combined_alpha),
    }, color, colors[anchor]


def build_candidates(library, xyz, scales, pairs, proposals):
    center, initial_scale, _, _ = proposals["projected"]
    offspring = np.linalg.norm(xyz[pairs]-center[:,None],axis=2)+SUPPORT*scales[pairs].max(2)
    children = [np.linalg.norm(p[0]-center,axis=1)+SUPPORT*p[1].max(1)
                for p in proposals.values()]
    fit_bound = math.sqrt(2)*.04 + SUPPORT*initial_scale.max(1)*math.exp(.55)
    radius = np.maximum.reduce([offspring.max(1), fit_bound, *children])
    basis = np.broadcast_to(np.eye(3), (len(center),3,3))
    sphere = np.repeat((radius/SUPPORT)[:,None],3,axis=1)
    return CandidateBoxes(library, center, basis, sphere), center, radius


def evidence(beams, box, groups, native):
    beams_gpu = tensor(beams)
    pair = torch.from_numpy(box.pairs(beams)).cuda()
    a,b = groups[pair[:,1].long()].T
    left = torch.column_stack((pair[:,0],a))
    right = torch.column_stack((pair[:,0],b))
    old_a = pair_optical_thickness(beams_gpu,left,*native)
    old_b = pair_optical_thickness(beams_gpu,right,*native)
    observed_a = torch.bincount(pair[old_a[:,1]>=RAY_HIT,1].long(),minlength=len(groups))
    observed_b = torch.bincount(pair[old_b[:,1]>=RAY_HIT,1].long(),minlength=len(groups))
    dual = (observed_a >= 2) & (observed_b >= 2)
    return beams_gpu, pair, old_a+old_b, dual


def local_update(initial, update, shape):
    xyz, scale, rotation, opacity = initial
    if shape:
        shift, log_ratio, angle = update[:,:2], update[:,2:4], update[:,4]
        tangent = rotation[:,:,:2]
        xyz = xyz + torch.bmm(tangent,shift.unsqueeze(-1)).squeeze(-1)
        scale = torch.cat((scale[:,:2]*log_ratio.exp(),scale[:,2:]),dim=1)
        cs,sn = angle.cos()[:,None],angle.sin()[:,None]
        first, second, normal = rotation.unbind(2)
        rotation = torch.stack((cs*first+sn*second, cs*second-sn*first, normal),dim=2)
    return xyz, scale, rotation, (torch.logit(opacity)+update[:,5]).sigmoid()


def fit(initial, evidence_a, steps, shape, balanced):
    rays,pair,target,_ = evidence_a
    group = pair[:,1].long()
    x = torch.nn.Parameter(target.new_zeros((len(initial[0]),6)))
    if balanced:
        # Give each group's measured hit and surrounding rays equal total weight.
        # The positivity mask is frozen from the two old Gaussians.
        hit = target[:,1] >= RAY_HIT
        bins = 2*group + hit.long()
        common = torch.bincount(bins,minlength=2*len(x)).clamp_min(1).float()
        weight = .5*common[bins].reciprocal()
    else:
        common = torch.bincount(group,minlength=len(x)).clamp_min(1).float()
        weight = common[group].reciprocal()
    limit = tensor([.04, .04, .55, .55, .6, 1.8])
    optimizer = torch.optim.Adam([x], lr=.015, fused=True)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        current = local_update(initial, x, shape)
        prediction = pair_optical_thickness(rays,pair,*current)
        error = F.smooth_l1_loss(prediction,target,beta=.05,reduction="none")
        (error.sum(1)*weight).sum().backward()
        optimizer.step()
        with torch.no_grad():
            x.clamp_(-limit,limit)
    return tuple(t.detach() for t in local_update(initial,x,shape))


@torch.inference_mode()
def check_evidence(evidence_b, variants):
    rays,pair,target,_ = evidence_b
    hit = target[:,1] >= RAY_HIT
    if not bool(hit.any()):
        raise ValueError("No fold-B hit contribution for the real merges")
    result = {}
    for key,p in variants.items():
        prediction = pair_optical_thickness(rays,pair,*p)
        difference = prediction-target
        result[key] = dict(
            candidates=len(pair), positive_hit=int(hit.sum()),
            hit_absolute_error=float(difference[hit,1].abs().mean()),
            hit_loss=float((-difference[hit,1]).clamp_min(0.).mean()),
            prefix_increase=float(difference[:,0].clamp_min(0.).mean()))
    return result


def as_ply(path, original, groups, params, merged_colors):
    keep = np.ones(len(original[0]),dtype=bool)
    keep[groups.ravel()] = False
    xyz, scale, rotation, opacity = (p.detach().cpu().numpy() for p in params)
    old_xyz, old_log_scale, old_rotation, old_logit, old_sh = original
    q = Rotation.from_matrix(rotation).as_quat()[:,[3,0,1,2]]
    center = np.concatenate((old_xyz[keep],xyz))
    log_scale = np.concatenate((old_log_scale[keep],np.log(scale)))
    quat = np.concatenate((old_rotation[keep],q))
    logit_alpha = np.concatenate((old_logit[keep],logit(opacity.clip(1e-7,1-1e-7))))
    sh = np.concatenate((old_sh[keep],merged_colors))
    names = ["x","y","z",*[f"f_dc_{k}" for k in range(3)],
             *[f"f_rest_{k}" for k in range((sh.shape[1]-1)*3)], "opacity",
             *[f"scale_{k}" for k in range(3)], *[f"rot_{k}" for k in range(4)]]
    packed = np.column_stack((center,sh[:,0],sh[:,1:].transpose(0,2,1).reshape(len(sh),-1),
                              logit_alpha,log_scale,quat))
    if not np.isfinite(packed).all():
        raise ValueError(f"Nonfinite map parameters in {path}")
    records = np.empty(len(center), dtype=[(name,"<f4") for name in names])
    for name,column in zip(names,packed.T,strict=True):
        records[name] = column
    PlyData([PlyElement.describe(records,"vertex")]).write(path)


def run(args):
    start = perf_counter()
    torch.set_num_threads(2)
    scene,_ = load_cloud(args.model)
    centers,scales,alpha,colors = [scene[k].detach().cpu().numpy()
                                 for k in ("means","scales","opacities","colors")]
    raw = PlyData.read(args.model)["vertex"].data
    log_scale = np.column_stack([raw[f"scale_{i}"] for i in range(3)])
    quat = np.column_stack([raw[f"rot_{i}"] for i in range(4)])
    original = centers,log_scale,quat,raw["opacity"],colors
    axes = matrix_from_scene(scene)
    native = tuple(tensor(v) for v in (centers,scales,axes,alpha))
    samples,beams,frames = acquire(args.packets,args.rays)
    prepare_s = perf_counter()-start
    start_candidates = perf_counter()
    pairs,points,normal,thick,proposal_report = propose(centers,scales,colors,samples)
    shapes,sh,anchor_sh = initialize(centers,axes,scales,alpha,colors,pairs,points,normal,thick)
    box,_,_ = build_candidates(args.library,centers,scales,pairs,shapes)
    ev_a = evidence(beams[0],box,torch.from_numpy(pairs).cuda(),native)
    ev_b = evidence(beams[1],box,torch.from_numpy(pairs).cuda(),native)
    # Accept only pairs with an original window contribution in both independently observed folds.
    observed = [torch.bincount(link[target[:,1]>=RAY_HIT,1].long(),minlength=len(pairs)) >= 2
                for _,link,target,_ in (ev_a,ev_b)]
    selected = (observed[0] & observed[1]).cpu().numpy()
    if not selected.any():
        raise ValueError("No pair has adequate measured hit observations in both folds")
    pairs, sh, anchor_sh = pairs[selected],sh[selected],anchor_sh[selected]
    shapes = {k:tuple(v[selected] for v in shape) for k,shape in shapes.items()}
    box, roi, radius = build_candidates(args.library,centers,scales,pairs,shapes)
    group_ids = torch.from_numpy(pairs).cuda()
    ev_a, ev_b = (evidence(rays,box,group_ids,native) for rays in beams)
    torch.cuda.synchronize()
    candidates_s = perf_counter()-start_candidates
    variants = {k:tuple(tensor(x) for x in value) for k,value in shapes.items()}
    fits = {}
    for name, shape, balanced in (("opacity",False,False), ("footprint",True,False),
                                  ("balanced_opacity",False,True), ("balanced",True,True)):
        began = perf_counter()
        variants[name] = fit(variants["projected"], ev_a,args.steps,shape,balanced)
        torch.cuda.synchronize()
        fits[name] = perf_counter()-began
    args.output.mkdir(parents=True,exist_ok=False)
    paths = {"free":str(args.model.resolve())}
    write_times = {}
    for mode, model in variants.items():
        began = perf_counter()
        path = args.output / f"{mode}.ply"
        as_ply(path,original,pairs,model,anchor_sh if mode == "prune" else sh)
        write_times[mode] = perf_counter()-began
        paths[mode] = str(path.resolve())
    stage_s = perf_counter()-start
    write_json(args.output/"manifest.json",paths)
    np.savez_compressed(args.output/"merge_support.npz",groups=pairs,xyz=roi,radius=radius)
    report = dict(**proposal_report, initial_count=len(centers), actual_merges=len(pairs),
                  final_count=len(centers)-len(pairs), frames_by_fold=frames,
                  rays_by_fold=list(map(len,beams)), fit_links=len(ev_a[1]), audit_links=len(ev_b[1]),
                  both_donors_with_hits_in_both_folds=int((ev_a[3] & ev_b[3]).sum()),
                  steps=args.steps, prepare_s=prepare_s, propose_s=candidates_s, fit_s=fits,
                  write_s=write_times, merge_wall_s=stage_s, independent_fold_b=check_evidence(ev_b,variants))
    write_json(args.output/"merge.json",report)
    print({k:v for k,v in report.items() if k!="frames_by_fold"},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("packets","rays","model","library","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--steps",type=int,default=36)
    run(parser.parse_args())
