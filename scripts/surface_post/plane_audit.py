"""Fixed plane probes from held-out world returns, generated only for scoring."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from bench import DATA,WH,read,load_scans,path
from edge_audit import load


def reference():
    _,keys,names,poses,k,_ = read()
    scans = load_scans(DATA,Path('../FAST-LIVO2/runs'),set(names))
    raw = []
    for name,pose in zip(names,poses[len(keys):],strict=True):
        x = scans[name]
        cam = (x-pose[:3,3])@pose[:3,:3]
        uv = (cam@k.T)[:,:2]/cam[:,2:]
        valid = (cam[:,2]>1)&(cam[:,2]<40)&(uv>=0).all(1)&(uv<WH).all(1)
        raw.append(x[valid])
    points = np.concatenate(raw)
    probes = points[np.random.default_rng(711).choice(len(points),100000,replace=False)]
    dist,idx = cKDTree(points).query(probes,k=32,workers=4)
    near = points[idx]
    centers = near.mean(1)
    dx = near-centers[:,None]
    lam,U = np.linalg.eigh(dx.transpose(0,2,1)@dx/32)
    valid = (dist[:,-1]<.25)&(lam[:,0]<.01**2)&(lam[:,1]>.25*lam[:,2])&(lam[:,0]<.06*lam[:,1])
    return centers[valid],U[valid,:,0]


def score(key,centers,n):
    p = load(path(key)/'map.pt')
    keep = p['opacity'].numpy()>.1
    x = p['xyz'].numpy()[keep]
    d,j = cKDTree(x).query(centers,workers=4)
    q = p['quat'].numpy()[keep][j]
    s = p['scale'].numpy()[keep][j]
    basis = Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    shift = np.abs(((x[j]-centers)*n).sum(1))
    normal_radius = 3*np.linalg.norm((n[:,None]@basis)[:,0]*s,axis=1)
    return dict(active=int(keep.sum()),nearest_mm=float(1000*np.median(d)),
                offset_mm=float(1000*np.median(shift)),normal_radius_mm=float(1000*np.median(normal_radius)),
                extent_mm=float(1000*np.median(shift+normal_radius)),
                within50=float(((d<.1)&(shift+normal_radius<.05)).mean()))


def main(out,ids):
    start = perf_counter()
    centers,n = reference()
    result = {}
    for key in ['E119','E120',*ids]:
        result[key] = score(key,centers,n)
        print(key,*[round(v,4) for v in result[key].values()],flush=True)
    (path(out)/'planes.json').write_text(json.dumps(dict(probes=len(n),results=result,
                                                      seconds=perf_counter()-start),indent=2))


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
