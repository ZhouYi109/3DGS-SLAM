"""Paired depth jump, bandwidth and integrity checks. CPU only. Never an optimizer input."""
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def load(f):
    return torch.load(f,map_location='cpu',weights_only=True)


def jumps(depth):
    offset = 0
    result = []
    for img in depth:
        y,x = np.where(np.isfinite(img))
        z = img[y,x]
        pairs = cKDTree(np.stack([x,y],1)).query_pairs(6,output_type='ndarray')
        u,v = pairs.T
        gap = np.abs(z[u]-z[v])
        valid = (gap>.4)&(gap>.2*np.minimum(z[u],z[v]))
        if valid.any():
            stage = pairs[valid]
            stage.sort(1)
            swap = z[stage[:,0]]>z[stage[:,1]]
            stage[swap] = stage[swap,::-1]
            result.append(stage+offset)
        offset += len(z)
    return np.concatenate(result) if result else np.empty((0, 2), dtype=np.int64)


def check(root,indices,depth):
    pred,alpha,target = load(root).numpy().T
    assert np.array_equal(target,depth)
    i,j = indices.T
    valid = (alpha>=.85)
    ok = (np.abs(pred/target-1)<.1)&valid
    def val(x):
        return float(x.mean())
    return dict(pairs=len(indices),near=val(ok[i]),far=val(ok[j]),both=val(ok[i]&ok[j]),
                ordered=val((pred[i]<pred[j])&valid[i]&valid[j]),
                support5=val((np.abs(pred/target-1)<.05)&valid))


def model_stats(d):
    summary = json.loads((d/'summary.json').read_text())
    p = load(d/'map.pt')
    n = summary['details']['paired']
    s = p['scale'].numpy()
    assert len(s)==summary['count'] and (s>0).all() and n%2==0
    fixed = p['fixed'].numpy()
    ratio = s[:,2]/s[:,:2].min(1)
    result = dict(flat_fraction=float(fixed.mean()),thin=float((ratio<=.12001).mean()))
    assert (ratio[fixed]<=.12001).all()
    if n:
        assert p['locked'][-n:].all()
        q = p['quat'][-n:].numpy()
        mat = Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
        x = p['xyz'][-n:].numpy()
        # Recover the estimated hinge from each site independently.
        center = x-.03025*mat[:,:,1]
        diff = np.linalg.norm(center[::2]-center[1::2],axis=1)
        max_sigma = max(s[-n:,1])
        result.update(paired=n,hinge_gap_mm=float(np.max(diff)*1000),
                      max_two_sigma_mm=float(2000*max_sigma))
        assert np.max(diff)<.0001 and max_sigma*2<.03025
    return result


def main(destination,ids):
    start = perf_counter()
    folder = Path('runs/E086')
    lidar = load(folder/'lidar.pt').numpy()
    pairs = jumps(lidar)
    depth = lidar[np.isfinite(lidar)]
    del lidar
    report = {}
    for key in ('E069','E072'):
        report[key] = check(folder/(key+'.pt'),pairs,depth)
    for name in ids:
        d = Path('runs')/name
        report[name] = dict(**check(d/'depth.pt',pairs,depth),**model_stats(d))
        print(name,report[name],flush=True)
    out = Path('runs')/destination
    out.mkdir(exist_ok=True,parents=True)
    (out/'edges.json').write_text(json.dumps(dict(results=report,seconds=perf_counter()-start),indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    main(sys.argv[1],sys.argv[2:])
