"""E081. A categorical ray integral for mutually exclusive placements of each asset."""
import csv
import json
import sys
from itertools import product
from time import perf_counter
from pathlib import Path

import numpy as np
import torch

from exposure_test import read,render,rays
from marginal import prefix
from edit_budget import constrained


def categorical(ray,obj,state,a,prob,power,independent=False):
    """One pass after sorting. Weighted moments include this placement's prior."""
    g=ray*len(prob)+obj
    h=g*prob.shape[1]+state
    order=h.argsort(stable=True)
    own=torch.empty_like(a)
    l=power*torch.log1p(-a)
    own[order]=prefix(l[order],h[order])
    p=prob[obj,state]
    if independent:
        before=1-p+p*own.exp()
        after=1-p+p*(own+l).exp()
        diff=after.clamp_min(1e-25).log()-before.clamp_min(1e-25).log()
        vis=prefix(diff,ray)-before.clamp_min(1e-25).log()+own
    else:
        # Each hit changes exactly one term of sum_s p_s T_s^power.
        delta=p.double()*own.double().exp()*l.double().expm1()
        index=g.argsort(stable=True)
        prev=torch.empty_like(delta)
        prev[index]=segment64(delta[index],g[index])
        before=(1+prev).clamp_min(1e-12)
        after=(1+prev+delta).clamp_min(1e-12)
        diff=(after.log()-before.log()).float()
        # Deterministic objects have log factor exactly equal to their own prefix.
        fixed=p==1
        diff=torch.where(fixed,l,diff)
        vis=prefix(diff,ray)-torch.where(fixed,own,before.log().float())+own
    return p*a.pow(power)*vis.clamp_max(0).exp()


def segment64(x,keys):
    i=torch.arange(len(x),device=x.device)
    starts=torch.where(keys!=keys.roll(1),i,0).cummax(0).values
    s=torch.cat([x.new_zeros(1),x.cumsum(0)])[:-1]
    return s-s[starts]


def verify():
    torch.manual_seed(185)
    pr=torch.tensor([[1.,0.,0.],[.6,.2,.2],[.4,.35,.25],[.6,.25,.15]])
    errors=[]
    for power in (1,2):
        for _ in range(15):
            ray=torch.arange(256)//32
            obj=torch.randint(0,4,ray.shape)
            s=torch.randint(0,3,ray.shape)*(obj>0)
            a=torch.rand(256)*.92
            truth=torch.zeros_like(a)
            for conf in product(range(3),repeat=3):
                z=torch.tensor([0,*conf])
                prob=pr[torch.arange(4),z].prod()
                w=a*(z[obj]==s)
                truth+=prob*(w*prefix(torch.log1p(-w),ray).exp()).pow(power)
            actual=categorical(ray,obj,s,a,pr,power)
            errors.append(float((actual-truth).abs().max()))
            torch.testing.assert_close(actual,truth,atol=6e-6,rtol=1e-4)
    return max(errors)


def placement_scene(scene,ids,offsets,prob):
    # Expand only the alternatives with nonzero prior.
    s,index=torch.where(prob[ids].T>0)
    virtual={key:v[index] for key,v in scene.items()}
    virtual['means']+=offsets[ids[index],s]
    return virtual,index,s


def rank(virtual,base,state,ids,views,k,calib,pr):
    scores={m:torch.zeros_like(ids,dtype=torch.float32) for m in
            ('asset','multi','expected','exact','independent','mc4','mc16')}
    gen=torch.Generator().manual_seed(555)
    configs=torch.multinomial(pr.cpu(),16,replacement=True,generator=gen).T.cuda()
    for t,name in enumerate(calib):
        _,meta=render(virtual,views[name],k)
        r,idx,a=rays(meta,t%16)
        index=base[idx]
        obj=ids[index]
        s=state[idx]
        primary=s==0
        w0=a*prefix(torch.log1p(-a)*primary,r).exp()*primary
        key=(r*len(pr)+obj)*3+s
        order=key.argsort(stable=True)
        own=torch.empty_like(a)
        own[order]=prefix(torch.log1p(-a[order]),key[order])
        iso=(a*own.exp()).square()
        scores['asset'].index_add_(0,index,iso*primary)
        scores['multi'].index_add_(0,index,iso*pr[obj,s])
        for mode in ('exact','independent'):
            m=categorical(r,obj,s,a,pr,1,mode=='independent')
            e=categorical(r,obj,s,a,pr,2,mode=='independent')
            if mode=='exact':
                scores['expected'].index_add_(0,index,e)
            scores[mode].index_add_(0,index,(e-2*m*w0+pr[obj,s]*w0.square()).clamp_min(0))
        mc=0.
        for i,on in enumerate(configs,1):
            flag=on[obj]==s
            mc=mc+flag*(a*prefix(torch.log1p(-a)*flag,r).exp()-w0).square()
            if i in (4,16):
                scores['mc'+str(i)].index_add_(0,index,mc/i)
        if t%24==0:
            print(t,len(a),flush=True)
    return scores


@torch.no_grad()
def main(root,out):
    start=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    proof=verify()
    scene,ids,views,k,train,test,data=read(root)
    n=int(ids.max())+1
    gen=torch.Generator().manual_seed(41027)
    pr=torch.tensor([[.6,.2,.2]],device='cuda').repeat(n,1)
    pr[:2]=torch.tensor([1.,0.,0.],device='cuda')
    # Two displacements per asset. Combinations are unknown at scoring time.
    delta=torch.randn(n,3,3,generator=gen).cuda()
    offsets=torch.nn.functional.normalize(delta,dim=2)*torch.tensor([0.,.55,1.25],device='cuda')[None,:,None]
    t=perf_counter()
    virtual,base,state=placement_scene(scene,ids,offsets,pr)
    scores=rank(virtual,base,state,ids,views,k,train[::12],pr)
    plans={}
    audit={}
    for ratio in (.5,.75):
        count=int(len(ids)*ratio)
        cases={}
        for name,val in scores.items():
            if name in ('asset','multi','expected'):
                active=torch.zeros_like(ids,dtype=torch.bool)
                active[val.topk(count).indices]=True
            else:
                active,cert=constrained(scores['asset'],val,count)
                audit[str(ratio)+name]=cert
            cases[name]=active
        plans[ratio]=cases
    torch.cuda.synchronize()
    setup=perf_counter()-t
    torch.save(dict(plans=plans,offsets=offsets,prob=pr),out/'plans.pt')
    rows=[]
    t=perf_counter()
    states=torch.multinomial(pr.cpu(),6,replacement=True,generator=gen).T.cuda()
    for j,z in enumerate(states):
        dist=offsets[torch.arange(n),z]
        for noise in (0,.15):
            if noise:
                dist=dist+noise*torch.nn.functional.normalize(torch.randn(n,3,generator=gen).cuda(),dim=1)*(z>0)[:,None]
            posed=dict(scene,means=scene['means']+dist[ids])
            for name in test:
                ref=render(posed,views[name],k)[0]
                orig=render(scene,views[name],k)[0]
                roi=(orig.float()-ref).abs().amax(2)>=15
                area=int(roi.sum())
                for ratio,cases in plans.items():
                    for method,mask in cases.items():
                        pred=render(posed,views[name],k,mask)[0]
                        err=((pred.float()-ref)/255).square().mean(2)
                        rows.append(dict(run=j,noise=noise,image=name,method=method,ratio=ratio,
                                         pixels=area,sse=float(err[roi].sum()),scene=float(err.mean())))
        print('tested',j,flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info=dict(verification=proof,scoring_s=setup,eval_s=perf_counter()-t,wall_s=perf_counter()-start,
              states=states.tolist(),certificates=audit)
    (out/'summary.json').write_text(json.dumps(info,indent=2))
    print('done',proof,info['wall_s'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
