"""Blind analytic crease controls for the shared-line chart operator. No rendered test images."""
from time import perf_counter
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from surface import charts, paired, unit, dot, voxel, average


def generate(angle,ratio,kind,seed=105):
    gen = np.random.default_rng(seed)
    n = 40
    middle = (np.arange(n)[:,None]*np.array([1,0,0])+.5)*.54
    middle += gen.uniform(-.034,.034,(n,3))
    r = Rotation.random(n,random_state=gen).as_matrix()
    ax,a,b = (r[:,:,i] for i in range(3))
    if kind == 'parallel':
        a2 = a
    else:
        a2 = np.cos(np.deg2rad(angle))*a+np.sin(np.deg2rad(angle))*b
    basis = np.stack([a,a2],1)
    ns = np.cross(ax[:,None],basis)
    parts = []
    for i,size in enumerate([320,320//ratio]):
        along = gen.uniform(-.175,.175,(n,size,1))
        side = gen.uniform(0,.173,(n,size,1))
        if kind == 'gap':
            side = .119+side*.32
        if kind == 'cross':
            side = (side-.0865)*2
        x = middle[:,None]+ax[:,None]*along+basis[:,i,None]*side
        if kind == 'parallel':
            x += i*.06*b[:,None]
        x += gen.normal(0,.002,x.shape)
        normals = ns[:,i,None]+gen.normal(0,.065,x.shape)
        normals *= gen.choice([-1,1],size=(n,size,1))
        parts.append(np.concatenate([x,normals,np.full_like(side,i)],2))
    pts = torch.tensor(np.concatenate(parts,1).reshape(-1,7),dtype=torch.float32)
    return pts[:,:3],unit(pts[:,3:6]),pts[:,6:],*[torch.tensor(v,dtype=torch.float32) for v in (middle,ax,basis,ns)]


def evaluate(angle,ratio,kind,spectral=False,seed=105):
    x,n,c,mid,axis,basis,norm = generate(angle,ratio,kind,seed)
    w = torch.ones_like(c)
    t = charts(x,n,w,spectral=spectral)
    y,cc,ii,*_ = paired(x,c,w,t)
    # Check a plain voxel colour mixture with a hidden binary indicator for true side.
    _,g = torch.unique(voxel(x,.045),return_inverse=True)
    mix = average(c,w,g,int(g.max())+1)
    info = dict(angle=angle,ratio=ratio,kind=kind,scenes=len(mid),found=int(t['wedge'].sum()),
                pairs=len(y)//2,voxel_mixed=int(((mix>.05)&(mix<.95)).sum()),voxel_total=len(mix))
    if not len(y) or kind!='crease':
        return info
    sample = (y[:,0]/.54).floor().long()
    assert int(sample.min())>=0 and int(sample.max())<len(mid)
    side = (cc[:,0]>.5).long()
    d = y-mid[sample]
    tangent = basis[sample,side]
    plane = norm[sample,side]
    binding = dot(tangent,d).flatten()
    err = dot(plane,d).abs().flatten()
    line = t['tangent'][ii]
    across = t['inward'][ii]
    # Actual 2-sigma transverse support projected onto the true half-plane.
    std = ((.033*dot(line,tangent)).square()+(.012*dot(across,tangent)).square()
           +(.00108*dot(t['norm'][ii],tangent)).square()).sqrt().flatten()
    along = dot(d,axis[sample]).flatten()
    gaps = []
    for j in range(len(mid)):
        s = along[::2][sample[::2]==j].sort().values
        if len(s)>1:
            gaps.extend(torch.diff(s).tolist())
    info.update(mixed=int(((cc>.05)&(cc<.95)).sum()),sites=len(y),
                same_side_pairs=int((side[::2]==side[1::2]).sum()),
                centers_cross=int((binding<0).sum()),support_cross=int((binding<2*std).sum()),
                median_mm=1000*float(err.median()),p95_mm=1000*float(err.quantile(.95)),
                gap_rate=float(np.mean(np.abs(np.array(gaps)-.055)<.002)) if gaps else None,
                gap_count=len(gaps),
                axial_mm=1000*float((along[::2]-along[1::2]).abs().mean()))
    return info


if __name__ == '__main__':
    import sys
    torch.set_num_threads(2)
    start = perf_counter()
    rows = [evaluate(a,r,'crease') for a in [45,65,90,125,150] for r in [1,4]]
    rows.extend(evaluate(90,1,k) for k in ['parallel','gap','cross'])
    if '--new' in sys.argv:
        rows = []
        for spectral in (False,True,'check') if '--check' in sys.argv else (False,True):
            for a,r,k in ([(a,r,'crease') for a in [45,65,90,125,150] for r in [1,4]]+
                          [(90,1,k) for k in ['parallel','gap','cross']]):
                rows.append(dict(spectral=spectral,**evaluate(a,r,k,spectral,29313 if '--check' in sys.argv else 11109)))
    out = Path('runs/E105' if '--check' in sys.argv else ('runs/E104' if '--new' in sys.argv else 'runs/E098'))
    out.mkdir(exist_ok=True,parents=True)
    (out/'diagnostics.json').write_text(json.dumps(dict(rows=rows,seconds=perf_counter()-start),indent=2))
    for r in rows:
        print(r['kind'],r['angle'],r['ratio'],r['found'],r['pairs'],r.get('mixed'),r.get('support_cross'),r.get('gap_rate'))
