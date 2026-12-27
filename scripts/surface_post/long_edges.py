"""Stress-test paired sites on meter-long creases cutting across many grid cells."""
import json
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from surface import unit, dot, charts, paired


def scene(angle,seed=493):
    n = 48
    rng = np.random.default_rng(seed)
    center = rng.uniform(-.25,.25,(n,3)) + np.arange(n)[:,None]*np.array([3,0,0])
    mat = Rotation.random(n,random_state=rng).as_matrix()
    axis,a,b = mat.transpose(2,0,1)
    sides = np.stack([a,np.cos(np.deg2rad(angle))*a+np.sin(np.deg2rad(angle))*b],axis=1)
    normal = np.cross(axis[:,None],sides)
    rows = []
    for side,count in enumerate([2000,500]):
        s = rng.uniform(-.60,.60,(n,count,1))
        t = rng.uniform(.0,.25,(n,count,1))
        xyz = center[:,None]+axis[:,None]*s+sides[:,side,None]*t
        ns = normal[:,side,None]+rng.normal(0,.065,xyz.shape)
        ns *= rng.choice([-1,1],size=(n,count,1))
        xyz += rng.normal(0,.002,xyz.shape)
        rows.append(np.concatenate([xyz,ns,np.full_like(s,side)],2))
    p = torch.Tensor(np.concatenate(rows,1).reshape(-1,7))
    return p[:,:3],unit(p[:,3:6]),p[:,6:],*[torch.Tensor(v) for v in (center,axis,sides,normal)]


def audit(angle,operator,holdout=False,seed=None):
    xyz,n,c,center,axis,side,normal = scene(angle,seed or (30817 if holdout else 493))
    w = torch.ones_like(c)
    t = charts(xyz,n,w,spectral='hybrid')
    y,cc,ii = paired(xyz,c,w,t)[:3]
    if operator is not None:
        y,cc,ii = operator(xyz,n,c,w,t,y,cc,ii)
    idx = (y[:,0]/3).round().long()
    label = (cc[:,0]>.5).long()
    delta = y-center[idx]
    across = side[idx,label]
    margin = dot(delta,across)
    width = .03025/3.65 if holdout and operator else (.03025/2.6 if holdout else .012)
    sigma = ((.033*dot(across,t['tangent'][ii])).square()+
             (width*dot(across,t['inward'][ii])).square()+(.09*width*dot(across,t['norm'][ii])).square()).sqrt()
    err = dot(delta,normal[idx,label]).abs()
    s = dot(delta,axis[idx]).flatten()[::2]
    gap,cover = [],[]
    for j in range(len(center)):
        ss = s[idx[::2]==j].sort().values
        gap.extend(torch.diff(ss).tolist())
        test = torch.linspace(-.57,.57,241)
        if len(ss):
            cover.append(float(((test[:,None]-ss[None]).abs().amin(1)<=.035).float().mean()))
        else:
            cover.append(0.)
    return dict(angle=angle,scenes=len(center),detected=sum(v>0 for v in cover),
            coverage=float(np.mean(cover)),pairs=len(y)//2,samples=len(y),
            wrong=int((label[::2]==label[1::2]).sum()),mixed=int(((cc>.05)&(cc<.95)).sum()),
            centers_cross=int((margin<0).sum()),two_sigma_cross=int((margin<2*sigma).sum()),
            three_sigma_cross=int((margin<3*sigma).sum()),
            p95_mm=float(err.quantile(.95))*1000,intervals=len(gap),
            uniform=int((np.abs(np.array(gap)-.055)<.002).sum()),
            big_gaps=int((np.array(gap)>.085).sum()))


if __name__ == '__main__':
    torch.set_num_threads(2)
    start = perf_counter()
    import sys
    from lattice import connect
    linked = '--link' in sys.argv
    entries = [audit(a,connect if linked else None) for a in [45,65,90,125,150]]
    out = Path('runs/E117' if linked else 'runs/E116')
    if '--holdout' in sys.argv:
        entries = [dict(linked=bool(op),**audit(a,op,True)) for op in (None,connect)
                   for a in [45,65,90,125,150]]
        out = Path('runs/E118')
    if '--verified' in sys.argv:
        from lattice import verify_pair
        entries = [dict(method=name,**audit(a,op,True,64893))
                   for name,op in [('local',None),('linked',connect),('verified',verify_pair)]
                   for a in [45,65,90,125,150]]
        out = Path('runs/E124')
    out.mkdir(exist_ok=True,parents=True)
    (out/'long.json').write_text(json.dumps(dict(rows=entries,seconds=perf_counter()-start),indent=2))
    for r in entries:
        print(r)
