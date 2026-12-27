"""E083: independently measure one 50% plan per method with real held-out RGB."""
import csv
import json
import sys
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics
from placement import categorical, placement_scene
from exposure_test import read,render,rays
from marginal import prefix
from edit_budget import constrained


def compute(scene,ids,views,k,train,pr,offsets,mode):
    if mode=='asset':
        from validation import plan
        return plan(scene,ids,views,k,train[::12],'isolated',pr[:,0])
    virtual,base,state=placement_scene(scene,ids,offsets,pr)
    score=torch.zeros_like(scene['opacities'])
    upper=torch.zeros_like(score)
    if mode=='mc16':
        configs=torch.multinomial(pr.cpu(),16,replacement=True,generator=torch.Generator().manual_seed(555)).T.cuda()
    for t,name in enumerate(train[::12]):
        _,meta=render(virtual,views[name],k)
        r,idx,a=rays(meta,t%16)
        index=base[idx]
        obj=ids[index]
        s=state[idx]
        primary=s==0
        key=(r*len(pr)+obj)*3+s
        order=key.argsort(stable=True)
        own=torch.empty_like(a)
        own[order]=prefix(torch.log1p(-a[order]),key[order])
        iso=(a*own.exp()).square()
        if mode=='multi':
            score.index_add_(0,index,iso*pr[obj,s])
            continue
        upper.index_add_(0,index,iso*primary)
        w0=a*prefix(torch.log1p(-a)*primary,r).exp()*primary
        if mode=='mc16':
            v=0.
            for on in configs:
                flag=on[obj]==s
                v=v+flag*(a*prefix(torch.log1p(-a)*flag,r).exp()-w0).square()/16
        else:
            m=categorical(r,obj,s,a,pr,1,mode=='independent')
            e=categorical(r,obj,s,a,pr,2,mode=='independent')
            v=(e-2*m*w0+pr[obj,s]*w0.square()).clamp_min(0)
        score.index_add_(0,index,v)
    if mode=='multi':
        mask=torch.zeros_like(ids,dtype=torch.bool)
        mask[score.topk(len(ids)//2).indices]=True
        return mask
    return constrained(upper,score,len(ids)//2)[0]


@torch.no_grad()
def main(root,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    lp=LPIPS().cuda().eval()
    scene,ids,views,k,train,test,data=read(root)
    old=torch.load(out.parent/'E081/plans.pt',weights_only=True,map_location='cuda')
    pr,offsets=old['prob'],old['offsets']
    _=compute(scene,ids,views,k,train[:1],pr,offsets,'exact')
    dummy=render(scene,views[test[0]],k)[0].permute(2,0,1)
    ImageMetrics(lp).add([(dummy,dummy)])
    scores={}
    records=[]
    for mode in ('asset','multi','independent','exact','mc16'):
        torch.cuda.synchronize()
        start=perf_counter()
        keep=compute(scene,ids,views,k,train,pr,offsets,mode)
        packed={n:v[keep] for n,v in scene.items()}
        torch.cuda.synchronize()
        build=perf_counter()-start
        metrics=ImageMetrics(lp)
        t=perf_counter()
        for name in test:
            rgb,_=render(packed,views[name],k)
            truth=torch.tensor(np.array(Image.open(data/'images'/name).convert('RGB')),device='cuda')
            metrics.add([(rgb.permute(2,0,1),truth.permute(2,0,1))])
        val=metrics.per_view_scores()
        torch.cuda.synchronize()
        elapsed=perf_counter()-t
        scores[mode]=dict(train=len(train),calibration=len(train[::12]),tests=len(test),build_s=build,
                          test_s=elapsed,wall_s=perf_counter()-start,count=int(keep.sum()),
                          differing_rows=int((old['plans'][.5][mode]!=keep).sum()),
                          **{key:float(v.mean()) for key,v in val.items()})
        print(mode,scores[mode],flush=True)
        for i,name in enumerate(test):
            records.append(dict(method=mode,image=name,**{key:float(v[i]) for key,v in val.items()}))
    (out/'summary.json').write_text(json.dumps(scores,indent=2))
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    cases=json.loads((out.parent/'E081/summary.json').read_text())['states']
    rows=[r for r in csv.DictReader((out.parent/'E081/metrics.csv').open())
          if float(r['noise'])==0 and float(r['ratio'])==.5 and int(r['pixels'])>=4096]
    table={(r['run'],r['image'],r['method']):float(r['sse']) for r in rows}
    pairs=sorted([(10*np.log10(s/table[j,n,'exact']),int(j),n) for (j,n,m),s in table.items() if m=='multi'])
    shown=[]
    for tag,q in [('low',.05),('median',.5),('high',.95)]:
        gain,j,n=pairs[round((len(pairs)-1)*q)]
        z=torch.tensor(cases[j],device=ids.device)
        posed=dict(scene,means=scene['means']+offsets[ids,z[ids]])
        ref=render(posed,views[n],k)[0]
        a,b=[render(posed,views[n],k,old['plans'][.5][m])[0] for m in ('multi','exact')]
        orig=render(scene,views[n],k)[0]
        roi=(orig.float()-ref).abs().amax(2)>=15
        def diff(x):
            return ((x.float()-ref).abs()*6).clamp_max(255).byte()
        for key,image in [('full',ref),('multi',a),('exact',b),('before',orig),('mask',roi.byte()*255),
                          ('err_multi',diff(a)),('err_exact',diff(b))]:
            Image.fromarray(image.cpu().numpy()).save(out/f'{tag}_{key}.png')
        shown.append(dict(tag=tag,gain=gain,run=j,image=n,eligible=len(pairs)))
    (out/'examples.json').write_text(json.dumps(shown,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
