"""Offline held-out test of actual coverage along a fitted plane normal."""
import json
import sys
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from plane_audit import reference,load,path


def score(key,points,normals):
    p = load(path(key)/'map.pt')
    x,q,s,a = [p[k].numpy() for k in ('xyz','quat','scale','opacity')]
    # Separate double-precision implementation using world-space covariance.
    axes = Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    root = axes*s[:,None]
    cov = root@root.transpose(0,2,1)
    precision = np.linalg.inv(cov)
    ids = cKDTree(x).query(points,k=32,workers=4)[1]
    scores = []
    for start in range(0,len(ids),2048):
        j = ids[start:start+2048]
        n = normals[start:start+len(j),None]
        d = x[j]-points[start:start+len(j),None]
        line = (precision[j]@n[...,None])[...,0]
        t = (d*line).sum(2)/(n*line).sum(2)
        residual = d-t[:,:,None]*n
        r2 = ((precision[j]@residual[...,None])[...,0]*residual).sum(2)
        response = a[j]*np.exp(-.5*r2)
        radius = 3*np.sqrt(((cov[j]@n[...,None])[...,0]*n).sum(2))
        extent = np.abs((d*n).sum(2))+radius
        scores.append(np.stack([np.where(extent<=limit,response,0).max(1)
                                for limit in (.025,.050,.100)],1))
    w = np.concatenate(scores)
    assert np.isfinite(w).all() and np.all((w>=0)&(w<1.00001))
    return dict(coverage=(w>=.5).mean(0).tolist(),mean_peak=w.mean(0).tolist())


def main(out,keys):
    start = perf_counter()
    p,n = reference()
    result = {}
    for key in keys:
        result[key] = score(key,p,n)
        print(key,np.round(result[key]['coverage'],4),flush=True)
    (path(out)/'footprints.json').write_text(json.dumps(dict(probes=len(p),extent_mm=[25,50,100],
                  peak_min=.5,results=result,seconds=perf_counter()-start),indent=2))


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
