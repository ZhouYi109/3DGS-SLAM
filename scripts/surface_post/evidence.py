"""Training-only depth evidence. Project returns as hits, never as camera free-space rays."""
from pathlib import Path
import json
import torch
from bench import BASE, DATA, clock, load_scans, path
from trial import take


@torch.no_grad()
def project_hits(points, views, k, h, w):
    # Pool world-space returns at camera pixels. No interpolation across gaps.
    results = []
    for v in views.split(12):
        depth = points.new_full((len(v),h*w+1),float('inf'))
        for p in points.split(262144):
            a,b,z = (v[:,:3,:3] @ p.T + v[:,:3,3:4]).unbind(1)
            u = k[0,0]*a/z+k[0,2]
            y = k[1,1]*b/z+k[1,2]
            good = (z>1)&(z<40)&(u>=0)&(u<w)&(y>=0)&(y<h)
            idx = torch.where(good,y.long()*w+u.long(),h*w)
            depth.scatter_reduce_(1,idx,z,'amin')
        results.append(depth[:,:-1].view(-1,h,w))
    return torch.cat(results)


def collect(d):
    names = d['names']
    plan = json.loads((BASE/'protocol.json').read_text())
    assert names==plan['keyframes'] and len(set(names))==331
    assert not set(names).intersection(n for g in plan['submaps'] for n in g['tests'])
    s = load_scans(DATA,Path('../FAST-LIVO2/runs'),set(names))
    assert set(s)==set(names)
    import numpy as np
    points = torch.as_tensor(np.concatenate([s[n] for n in names]),dtype=torch.float32,device='cuda')
    return points


def main(exp):
    start = clock()
    d = take(path('E087')/'rays.pt')
    names = d['names']
    points = collect(d)
    loaded = clock()
    z = project_hits(points,d['views'],d['k'],*d['pred'].shape[1:3])
    stop = clock()
    out = path(exp)
    torch.save(dict(depth=z.cpu(),points=points.cpu(),names=names),out/'hits.pt')
    saved = clock()
    valid = torch.isfinite(z)
    ratio = d['pred'][...,3].float()[valid]/z[valid]
    result = dict(keys=len(names),points=len(points),coverage=float(valid.float().mean()),
                  source_ratio_quantiles=ratio[::10].quantile(z.new_tensor([.01,.1,.25,.5,.75,.9,.99])).tolist(),
                  agree_5=float(((ratio-1).abs()<.05).float().mean()),
                  load_s=loaded-start,project_s=stop-loaded,wall_s=saved-start)
    print(result)
    (out/'hits.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    import sys
    main(sys.argv[1])
