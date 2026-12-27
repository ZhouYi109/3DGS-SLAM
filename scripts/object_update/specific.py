"""E077: sensitivity to object mobility priors on matched and permuted interventions."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from PIL import Image
from exposure_test import read, rays, render, tensor, psnr
from marginal import exposure, prefix


@torch.no_grad()
def main(root,out):
    start=perf_counter()
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    scene, ids, views, k, train, test, data = read(root)
    ranks = torch.load(out.parent/'E074/ranks.pt',weights_only=True)
    n=int(ids.max())+1
    gen=torch.Generator().manual_seed(77163)
    assignment=torch.empty(n,dtype=torch.long)
    assignment[torch.randperm(n,generator=gen)]=torch.arange(n)%4
    assignment[:2]=-1
    priors=[torch.where(assignment==j, .5, 1.).cuda() for j in range(4)]
    variants=['tied','independent','unconditional']
    scores = [{m:torch.zeros_like(scene['opacities']) for m in variants} for j in range(4)]
    t=perf_counter()
    for step,name in enumerate(train[::12]):
        _,meta=render(scene,views[name],k)
        r,idx,a=rays(meta, step%16)
        labels=ids[idx]
        for prob,score in zip(priors,scores):
            tied=exposure(a,r,labels,prob)
            indep=a.square()*prefix(torch.log1p(prob[labels]*(a.square()-2*a)),r).exp()
            for key,value in zip(variants,(tied,indep,tied*prob[labels])):
                score[key].index_add_(0,idx,value)
    def pick(rank):
        mask=torch.zeros_like(ids,dtype=torch.bool)
        mask[rank[:len(ids)//2].cuda()]=True
        return mask
    policies=[{m:pick(v.argsort(descending=True,stable=True)) for m,v in s.items()} for s in scores]
    shared={m:pick(ranks[m]) for m in ('static','isolated','object','risk')}
    policies=[{**p,**shared,'wrong':policies[(j+1)%4]['tied']} for j,p in enumerate(policies)]
    torch.cuda.synchronize()
    ts=perf_counter()-t
    rows=[]
    t=perf_counter()
    for j,policy in enumerate(policies):
        states=torch.rand(12,n,generator=gen).cuda() < priors[j]
        for v,name in enumerate(test):
            on=states[v%12][ids]
            orig=render(scene,views[name],k)[0]
            target=render(scene,views[name],k,on)[0]
            pix=(orig.float()-target).abs().amax(2)>=15
            area=int(pix.sum())
            for key,mask in policy.items():
                pred=render(scene,views[name],k,mask & on)[0]
                sq=((pred.float()-target)/255).square().mean(2)
                base=render(scene,views[name],k,mask)[0]
                reg=((base.float()-orig)/255).square().mean(2)
                rows.append(dict(group=j,image=name,method=key,pixels=area,sse=float(sq[pix].sum()),
                                 scene=float(sq.mean()),original=float(reg.mean())))
        print('finished group',j, flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary=dict(assignment=assignment.tolist(),calib=train[::12],tests=len(test),
                 scoring_s=ts,eval_s=perf_counter()-t,wall_s=perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(ts,summary['eval_s'],summary['wall_s'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
