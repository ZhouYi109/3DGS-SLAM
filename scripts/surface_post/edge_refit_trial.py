"""Refit small coplanar subsets of the E207 candidates rejected by edge evidence."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from lpipsPyTorch import LPIPS
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from bench import clock
from projected_edge_trial import (
    WINDOW, ReplacementSet, collect, decision, geometry_coverage, group_maps, run_mode, write_csv,
)
from region_trial import score_fit
from semantic_surface_trial import FIT, evaluate, heldout_geometry
from spill_trial import (
    BoundaryView, aggregate_boundary, depth_edge_views, original_data, photo_and_depth,
    training_boundaries,
)
from surface_region import voxel_means


MAX_DISTANCE = .14
PLANE_TOL = .025
COSINE_LIMIT = math.cos(math.radians(20))


def scene_points(cameras, group):
    result = []
    for camera in cameras:
        o = camera.observations.get(group)
        if o is None:
            continue
        y, x = o.pixels.T
        k = camera.k[0]
        z = o.depth
        rays = torch.stack(((x+.5-k[0,2])/k[0,0], (y+.5-k[1,2])/k[1,1], torch.ones_like(z)), 1)
        v = camera.view[0]
        world = (rays*z[:, None]-v[:3,3]) @ v[:3,:3]
        result.append(world.cpu().numpy())
    return voxel_means(np.concatenate(result), .024)


def local_planes(xyz, points):
    if len(points) < 6:
        return None
    distance, neighbors = cKDTree(points).query(xyz, k=min(16,len(points)))
    sample = points[neighbors]
    count = distance <= .18
    origin = (sample*count[..., None]).sum(1)/count.sum(1).clip(1)[:,None]
    delta = (sample-origin[:, None])*count[...,None]
    var, basis = np.linalg.eigh(delta.transpose(0,2,1)@delta/count.sum(1).clip(1)[:,None,None])
    good = (distance[:,0] <= MAX_DISTANCE) & (count.sum(1) >= 6)
    good &= (var[:,1] > .012**2) & (var[:,0] <= .018**2) & (var[:,0] < .18*var[:,1])
    return origin, basis, good


def supported_pairs(p, rows, points):
    """Pair donors whose local LiDAR-supported tangent planes agree."""
    xyz = p[rows,:3]
    plane = local_planes(xyz, points)
    if plane is None:
        return []
    origin, basis, good = plane
    normal = basis[:,:,0]
    i,j = np.triu_indices(len(rows),1)
    close = np.linalg.norm(xyz[i]-xyz[j],axis=1)
    parallel = np.abs((normal[i]*normal[j]).sum(1)) >= COSINE_LIMIT
    normal_gap_a = np.abs(((origin[j]-origin[i])*normal[i]).sum(1))
    normal_gap_b = np.abs(((origin[j]-origin[i])*normal[j]).sum(1))
    distance = (normal_gap_a <= PLANE_TOL) & (normal_gap_b <= PLANE_TOL)
    scale = np.sort(p[rows,7:10],axis=1)[:,-1]
    overlapping = close <= np.minimum(.13, 1.25*(scale[i]+scale[j]))
    valid = good[i] & good[j] & parallel & distance & overlapping
    pairs = np.column_stack((i[valid],j[valid]))
    used = set()
    edits = []
    for a,b in pairs[np.argsort(close[valid],kind='stable')]:
        if a in used or b in used:
            continue
        donors = rows[[a,b]]
        weight = p[donors,10]*np.prod(np.sort(p[donors,7:10],axis=1)[:,1:],axis=1)
        anchor = (a,b)[np.argmax(weight)]
        edits.append((donors, origin[anchor], basis[anchor], weight))
        used.update((a,b))
    return edits


def flatten_pair(p, group, point, basis, weight):
    anchor = p[group[np.argmax(weight)]]
    mat = Rotation.from_quat(anchor[[4,5,6,3]]).as_matrix()
    mat = mat*anchor[7:10]
    plane = basis[:,[2,1]]
    cov = (plane.T@mat)@(plane.T@mat).T
    var, vec = np.linalg.eigh(cov)
    tangent = plane@vec[:,::-1]
    axes = np.column_stack((tangent, np.cross(tangent[:,0], tangent[:,1])))
    normal = axes[:,2]
    shift = np.clip((point-anchor[:3])@normal,-PLANE_TOL,PLANE_TOL)
    xyz = anchor[:3]+shift*normal
    quat = Rotation.from_matrix(axes).as_quat()[[3,0,1,2]]
    scale = np.sqrt(np.maximum(var[::-1], .001**2))
    thick = min(np.linalg.norm(mat.T@normal),.008)
    alpha = 1-np.prod(1-p[group,10])
    color = np.average(p[group,11:],axis=0,weights=weight)
    return np.r_[xyz,quat,scale,max(thick,.001),np.clip(alpha,.01,.998),color].astype(np.float32)


def construct(old, original, semantic, scans, prior):
    prior_result = prior['results']['window_edges']
    selected = prior_result['selected']
    stats = prior['extended']
    parents = [i for i in old.ids if stats[str(i)]['enough'] and stats[str(i)]['edge_harmful']]
    rows = [old.groups[j] for j in selected]
    packed = [old.replacements[j].cpu().numpy() for j in selected]
    scores = [old.replacement_colors[j].cpu().numpy() for j in selected]
    origins = [dict(parent=j, kind='existing') for j in selected]
    p = original.cpu().numpy()
    opacity = semantic.cpu().numpy()
    for j in parents:
        points = scene_points(scans, j)
        for donor, at, basis, weight in supported_pairs(p, old.groups[j], points):
            rows.append(donor)
            packed.append(flatten_pair(p, donor, at, basis, weight))
            scores.append(np.average(opacity[donor],axis=0,weights=weight))
            origins.append(dict(parent=j,kind='refit_pair'))
    consumed = np.concatenate(rows)
    assert len(consumed) == len(np.unique(consumed))
    edits = ReplacementSet(original, semantic, rows,
                           torch.as_tensor(np.stack(packed),dtype=original.dtype,device=original.device),
                           torch.as_tensor(np.stack(scores),dtype=semantic.dtype,device=semantic.device),
                           np.zeros(len(rows),dtype=bool))
    return edits, parents, origins


@torch.no_grad()
def main(folder):
    torch.set_num_threads(2)
    folder.mkdir(parents=True)
    begin = clock()
    root = Path.home()/'remotecode-bit'
    prior = json.loads(Path('runs/E207/summary.json').read_text())
    p,s,views,k,train,test,data,old,groups,replacement,colors,cross = original_data(root,Path('runs/E201'))
    stage = clock()
    old_edits = ReplacementSet(p,s,groups,replacement,colors,cross)
    train_names = [n for n in train if WINDOW[0] <= int(Path(n).stem) <= WINDOW[1]]
    assert set(FIT).issubset(train_names) and len(train_names)==131
    full = old_edits.make(old_edits.ids)[0]
    scans, _, first = collect(train_names,data,root,views,k,old_edits,
                              (full,group_maps(old_edits,full)),audit=False)
    edits, parents, sources = construct(old_edits,p,s,scans,prior)
    proposal_s = clock()-stage
    shape_start = clock()
    shape = edits.make(edits.ids)[0]
    new_views, evidence, prep = collect(train_names,data,root,views,k,edits,(shape,group_maps(edits,shape)))
    train_stats = decision(evidence,new_views,edits.ids)
    write_csv(folder/'training-evidence.csv',evidence)
    evidence_s = clock()-shape_start

    photo_start = clock()
    photos = photo_and_depth(data,root,views,k,FIT,old['box'])
    masks = training_boundaries(root,data,views,k,train)
    bases = score_fit(photos,p,False),[cam.render(p,s,check=True) for cam in masks]
    train_setup = clock()-photo_start
    (scene,sem), result = run_mode('window_edges',edits,photos,masks,bases,
                                  {'window_edges':new_views},{'window_edges':train_stats},folder,targets=())
    frozen = clock()
    target_dir = root/'FlashSplat/runs/E052'
    manual, planes, _ = heldout_geometry(data,views,k,test,old['box'],target_dir)
    boundary = [BoundaryView(n,r,z,views[n],k) for n,(r,z,_,_) in manual.items()]
    base = [cam.render(p,s,check=True) for cam in boundary]
    donors = p[np.concatenate(groups),:3].cpu().numpy()  # Same E204 / E207 probes.
    edge_names = [n for n in test if 371 <= int(Path(n).stem) <= 515]
    edges = depth_edge_views(data,root,views,k,edge_names,donors)
    edge_base = [cam.render(p,s,check=True) for cam in edges]
    lp = LPIPS().cuda().eval()
    test_start = clock()
    score,_ = evaluate(scene,sem,views,k,test,data,lp,manual,planes,folder,'refit')
    score['holdout_boundary'] = aggregate_boundary(boundary,base,scene,sem)
    score['holdout_depth_edges'] = geometry_coverage(edges,edge_base,scene,sem)
    stop = clock()
    source_stats = [dict(**src, candidate=i, donor_ids=edits.groups[i].tolist(),
                         status=result['dispositions'][i], **train_stats[i])
                    for i,src in enumerate(sources)]
    summary = dict(parents=parents,sources=source_stats,common_read_s=stage-begin,
                   gather_existing=first,proposal_s=proposal_s,new_projection=prep,evidence_s=evidence_s,
                   train_setup_s=train_setup,test_setup_s=test_start-frozen,
                   train_s=proposal_s+evidence_s+result['replay_export_s'],
                   test_s=stop-test_start,wall_s=stop-begin,tests=len(test),train_frames=len(train_names),
                   fit=result,score=score)
    print('refit',len(sources),len(result['selected']),result['count'],
          result['reason_counts'],score['PSNR'],score['holdout_depth_edges']['max_loss'],flush=True)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exp')
    args = parser.parse_args()
    main(Path('runs')/args.exp)
