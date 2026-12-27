"""E080. End-to-end fixed-budget run, no target-view masks in map selection."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics
from exposure_test import read, render, rays, tensor
from marginal import prefix, exposure
from edit_budget import constrained


def plan(scene,ids,views,k,names,mode,prob):
    if mode=='full':
        return torch.ones_like(ids,dtype=torch.bool)
    u=torch.zeros_like(scene['opacities'])
    d=torch.zeros_like(u)
    gen=torch.Generator().manual_seed(1313)
    trials=torch.rand(16,len(prob),generator=gen).cuda()<prob
    for i,name in enumerate(names):
        _,meta=render(scene,views[name],k)
        ray,idx,alpha=rays(meta,i%16)
        labels=ids[idx]
        logt=torch.log1p(-alpha)
        key=ray*512+labels
        order=key.argsort(stable=True)
        own=torch.empty_like(alpha)
        own[order]=prefix(logt[order],key[order])
        u.index_add_(0,idx,(alpha*own.exp()).square())
        if mode=='isolated':
            continue
        w=alpha*prefix(logt,ray).exp()
        if mode=='exact':
            m=exposure(alpha,ray,labels,prob,1)
            s=exposure(alpha,ray,labels,prob,2)
            dd=prob[labels]*(s-2*w*m+w.square()).clamp_min(0)
        elif mode=='mc16':
            dd=0.
            for t in trials:
                flag=t[labels]
                dd=dd+flag*(alpha*prefix(logt*flag,ray).exp()-w).square()/16
        else:
            raise ValueError(mode)
        d.index_add_(0,idx,dd)
    n=len(ids)//2
    if mode=='isolated':
        active=torch.zeros_like(ids,dtype=torch.bool)
        active[u.topk(n).indices]=True
        return active
    return constrained(u,d,n)[0]


@torch.no_grad()
def main(root,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    lp=LPIPS().cuda().eval()
    scene, ids, views, k, train, test, data=read(root)
    prob=torch.full((int(ids.max())+1,),.70,device=ids.device)
    prob[:2]=1
    calib=train[::12]
    # Warm up projection, scoring and LPIPS. Account for map loading separately.
    plan(scene,ids,views,k,calib[:1],'exact',prob)
    dummy=render(scene,views[test[0]],k)[0].permute(2,0,1)
    ImageMetrics(lp).add([(dummy,dummy)])
    timings={}
    rows=[]
    pred={}
    for mode in ('full','isolated','exact','mc16'):
        torch.cuda.synchronize()
        start=perf_counter()
        mask=plan(scene,ids,views,k,calib,mode,prob)
        packed={n:v[mask] for n,v in scene.items()}
        torch.cuda.synchronize()
        build=perf_counter()-start
        metrics=ImageMetrics(lp)
        t=perf_counter()
        for name in test:
            rgb,_=render(packed,views[name],k)
            truth=torch.tensor(np.array(Image.open(data/'images'/name).convert('RGB')),device='cuda')
            metrics.add([(rgb.permute(2,0,1),truth.permute(2,0,1))])
        values=metrics.per_view_scores()
        torch.cuda.synchronize()
        elapsed=perf_counter()-t
        timings[mode]=dict(train=len(train),calibration=len(calib) if mode!='full' else 0,
                           tests=len(test),build_s=build,test_s=elapsed,wall_s=perf_counter()-start,
                           count=int(mask.sum()),**{k1:float(v.mean()) for k1,v in values.items()})
        print(mode,timings[mode],flush=True)
        for j,n in enumerate(test):
            rows.append(dict(image=n,mode=mode,**{key:float(v[j]) for key,v in values.items()}))
        pred[mode]=mask
    torch.save(pred,out/'masks.pt')
    (out/'summary.json').write_text(json.dumps(timings,indent=2))
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Independent translation stress. Move whole labels in the world frame;
    # changes include both vacated locations and newly occupied pixels.
    start=perf_counter()
    gen=torch.Generator().manual_seed(7979)
    records=[]
    for run in range(4):
        flag=(torch.rand(len(prob),generator=gen).cuda()>prob)
        shifts=torch.randn(len(prob),3,generator=gen).cuda()
        shifts=torch.nn.functional.normalize(shifts,dim=1)*(.25+.5*run)
        moved=dict(scene,means=scene['means']+(shifts*flag[:,None])[ids])
        for j,name in enumerate(test):
            ref=render(moved,views[name],k)[0]
            orig=render(scene,views[name],k)[0]
            roi=(orig.float()-ref).abs().amax(2)>=15
            area=int(roi.sum())
            for mode in ('isolated','mc16','exact'):
                rgb=render(moved,views[name],k,pred[mode])[0]
                err=((rgb.float()-ref)/255).square().mean(2)
                records.append(dict(run=run,image=name,method=mode,pixels=area,
                                    sse=float(err[roi].sum()),scene=float(err.mean())))
    with (out/'translate.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    (out/'translation.json').write_text(json.dumps(dict(seconds=perf_counter()-start)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
