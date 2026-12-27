"""E078. Minimize lost unocclusion response with a bounded worst-context exposure loss."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from exposure_test import read, rays, render
from marginal import exposure, prefix


def constrained(upper, change, k, slack=.10):
    """Feasible Lagrangian search. Return an a posteriori additive dual gap."""
    u, v = upper.double(), change.double()
    n = len(u)
    u, v = u/u.sum(), v/v.sum()
    def choose(lam):
        return torch.topk(v+lam*u, n-k, largest=False, sorted=False).indices
    base = torch.topk(u, n-k, largest=False, sorted=False).indices
    limit = u[base].sum()*(1+slack)
    def evaluate(lam):
        drop = choose(lam)
        loss, cost = v[drop].sum(), u[drop].sum()
        return drop, loss, cost, loss+lam*(cost-limit)
    lo, hi = 0., 1.
    best, val = base, v[base].sum()
    bound = torch.zeros_like(val)
    for _ in range(48):
        cand, loss, cost, lower = evaluate(hi)
        bound = torch.maximum(bound,lower)
        if cost <= limit:
            if loss < val:
                best,val = cand,loss
            break
        hi *= 2
    for _ in range(32):
        mid = (lo+hi)/2
        cand, loss, cost, lower = evaluate(mid)
        bound = torch.maximum(bound,lower)
        if cost <= limit:
            if loss < val:
                best,val = cand,loss
            hi = mid
        else:
            lo = mid
    mask = torch.ones(n, dtype=torch.bool, device=u.device)
    mask[best] = False
    assert int(mask.sum()) == k and u[best].sum() <= limit+1e-10
    return mask,dict(limit=float(limit),cost=float(u[best].sum()),drop=float(val),
                     base_drop=float(v[base].sum()),dual_gap=float(val-bound))


def statistics(scene, ids, views, k, train, priors):
    gen=torch.Generator().manual_seed(847)
    trials=[torch.rand(4,len(pr),generator=gen).cuda()<pr for pr in priors]
    u=torch.zeros_like(scene['opacities'])
    scores=[{m:torch.zeros_like(u) for m in ('exact','indep','sample4')} for _ in priors]
    for t,name in enumerate(train[::12]):
        _,meta=render(scene,views[name],k)
        ray,index,a=rays(meta,t%16)
        labels=ids[index]
        key=ray*512+labels
        order=key.argsort(stable=True)
        logt=torch.log1p(-a)
        static=a*prefix(logt,ray).exp()
        own=torch.empty_like(a)
        own[order]=prefix(logt[order],key[order])
        u.index_add_(0,index,(a*own.exp()).square())
        for pr,draw,out in zip(priors,trials,scores):
            p=pr[labels]
            mean=exposure(a,ray,labels,pr,1)
            energy=exposure(a,ray,labels,pr,2)
            exact=p*(energy-2*static*mean+static.square()).clamp_min(0)
            m=a*prefix(torch.log1p(-p*a),ray).exp()
            s=a.square()*prefix(torch.log1p(p*(a.square()-2*a)),ray).exp()
            indep=p*(s-2*static*m+static.square()).clamp_min(0)
            mc=0.
            for on in draw:
                flag=on[labels]
                mc=mc+flag*(a*prefix(logt*flag,ray).exp()-static).square()/len(draw)
            for method,val in zip(out,(exact,indep,mc)):
                out[method].index_add_(0,index,val)
    return u,scores


@torch.no_grad()
def main(root,out):
    start=perf_counter()
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    scene, ids, views, k, train, test, data=read(root)
    gen=torch.Generator().manual_seed(70529)
    n=int(ids.max())+1
    assignment=torch.empty(n,dtype=torch.long)
    assignment[torch.randperm(n,generator=gen)]=torch.arange(n)%4
    assignment[:2]=-1
    priors=[torch.where(assignment==j,.5,1.).cuda() for j in range(4)]
    priors.append(torch.where(assignment>=0,.7,1.).cuda())
    torch.cuda.synchronize()
    t=perf_counter()
    u,scores=statistics(scene, ids, views, k, train, priors)
    torch.cuda.synchronize()
    print('scores',perf_counter()-t,flush=True)
    plans,diagnostics={},{}
    for ratio in (.5,.75):
        count=int(ratio*len(u))
        base=torch.zeros_like(ids,dtype=torch.bool)
        base[u.topk(count).indices]=True
        for group,variants in enumerate(scores):
            policies={'isolated':base}
            for key,change in variants.items():
                mask,cert=constrained(u,change,count)
                policies[key]=mask
                diagnostics[f'{ratio}_{group}_{key}']=cert
            plans[ratio,group]=policies
        for j in range(4):
            plans[ratio,j]['wrong']=plans[ratio,(j+1)%4]['exact']
    torch.cuda.synchronize()
    elapsed=perf_counter()-t
    torch.save(plans,out/'plans.pt')
    rows=[]
    t=perf_counter()
    for j,prob in enumerate(priors):
        states=torch.rand(16,n,generator=gen).cuda()<prob
        for i,name in enumerate(test):
            on=states[i%16][ids]
            orig=render(scene,views[name],k)[0]
            target=render(scene,views[name],k,on)[0]
            pix=(orig.float()-target).abs().amax(2)>=15
            area=int(pix.sum())
            for ratio in (.5,.75):
                for key,mask in plans[ratio,j].items():
                    pred=render(scene,views[name],k,mask & on)[0]
                    sq=((pred.float()-target)/255).square().mean(2)
                    old=render(scene,views[name],k,mask)[0]
                    reg=((old.float()-orig)/255).square().mean(2)
                    rows.append(dict(group=j,image=name,method=key,ratio=ratio,pixels=area,
                        sse=float(sq[pix].sum()),scene=float(sq.mean()),original=float(reg.mean())))
        print('tested',j,flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    info=dict(scoring_s=elapsed,eval_s=perf_counter()-t,wall_s=perf_counter()-start,
              assignment=assignment.tolist(),certificates=diagnostics)
    (out/'summary.json').write_text(json.dumps(info,indent=2))
    print(info['wall_s'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
