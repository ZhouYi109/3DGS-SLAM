"""E075: exact L2 distance of two transmittance paths under whole-object switches."""
import csv
import json
import sys
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from exposure_test import read, rays, render, tensor, psnr
from marginal import prefix


def kernel(log_product, ray, group, order, prob):
    """E[T_a T_b] after each hit. log_product contains log((1-a)(1-b))."""
    own = torch.empty_like(log_product)
    own[order] = prefix(log_product[order], group[order])
    def mix(x):
        return torch.where(prob == 1, x, ((1-prob)+prob*x.exp()).clamp_min(1e-30).log())
    increment = mix(own+log_product)-mix(own)
    return (prefix(increment, ray)+increment).exp()


def verify():
    torch.manual_seed(74)
    ray = torch.arange(63)//9
    obj = torch.randint(0,4,(63,))
    key = ray*4+obj
    p = torch.tensor([1., .3, .8, .4])
    la = torch.log1p(-.95*torch.rand(63))
    lb = torch.log1p(-.95*torch.rand(63)).requires_grad_()
    lp = la+lb
    exact = 0.
    for bits in product([0,1],repeat=len(p)):
        on = torch.tensor(bits)
        chance = torch.where(on.bool(), p, 1-p).prod()
        exact += chance*((lp*on[obj]).reshape(7,9).cumsum(1).flatten()).exp()
    got = kernel(lp,ray,key,key.argsort(stable=True),p[obj])
    g, h = [torch.autograd.grad(v.sum(), lb)[0] for v in (exact, got)]
    torch.testing.assert_close(got, exact, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(g, h, atol=5e-6, rtol=2e-5)
    return [float((got.detach()-exact.detach()).abs().max()),float((g-h).abs().max())]


@torch.no_grad()
def cache(scene, ids, views, k, train):
    chunks = []
    for t, name in enumerate(train[::12]):
        _, meta = render(scene, views[name], k)
        r, index, alpha = rays(meta,t%16)
        sel = ((r//640//4*19+r%640//4*7+t)%8 == 0)
        ray, idx, a = r[sel], index[sel], alpha[sel]
        key = ray*512+ids[idx]
        order = key.argsort(stable=True)
        chunks.append((idx, a, ray, key, order))
    return chunks


def fit(chunks, mask, ids, opacity, mode):
    prob = torch.full_like(ids,.7,dtype=torch.float32)
    prob[ids<2] = 1.
    delta = torch.zeros_like(opacity,requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=.30)
    base = torch.logit(opacity.clamp(.00001,.99999))
    for epoch in range(6):
        for j in range(0,len(chunks),8):
            optimizer.zero_grad(set_to_none=True)
            new_opacity = (base+delta).sigmoid()*mask
            loss = 0.
            for idx,a,ray,key,order in chunks[j:j+8]:
                b = (a * (new_opacity[idx]/opacity[idx].clamp_min(1e-7))).clamp(0,.999)
                u, v = torch.log1p(-a), torch.log1p(-b)
                if mode == 'kernel':
                    q = prob[idx]
                    def K(x):
                        return kernel(x, ray, key, order, q)
                    err = K(2*u)+K(2*v)-2*K(u+v)
                else:
                    def path(x):
                        if mode == 'separate':
                            z = torch.empty_like(x)
                            z[order] = prefix(x[order], key[order])
                        else:
                            z = prefix(x, ray)
                        return (z+x).exp()
                    err = (path(u)-path(v)).square()
                end = (ray != ray.roll(-1)).float()
                loss = loss + (err*(a+end)).sum()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.clamp_(-2,3)
    return (base+delta.detach()).sigmoid()


def main(root,out):
    start = perf_counter()
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True, parents=True)
    proof = verify()
    scene, ids, views, k, train, test, data = read(root)
    ranks = torch.load(out.parent/'E074/ranks.pt', weights_only=True)
    torch.cuda.synchronize()
    t = perf_counter()
    chunks = cache(scene, ids, views, k, train)
    torch.cuda.synchronize()
    timing = dict(cache=perf_counter()-t)
    cases = {}
    for ranking in ('isolated','object'):
        mask = torch.zeros_like(ids,dtype=torch.bool)
        mask[ranks[ranking][:len(ids)//2].cuda()] = True
        for mode in ('raw','static','separate','kernel'):
            t = perf_counter()
            key = ranking+'_'+mode
            op = scene['opacities'] if mode=='raw' else fit(chunks,mask,ids,scene['opacities'],mode)
            torch.cuda.synchronize()
            assert torch.isfinite(op).all()
            timing[key] = perf_counter()-t
            cases[key] = (mask,op)
            print(key, timing[key],flush=True)
    torch.save({key:(v[0].cpu(),v[1].cpu()) for key,v in cases.items()}, out/'fitted.pt')
    del chunks
    rows = []
    t = perf_counter()
    gen = torch.Generator().manual_seed(84063)
    changes = torch.rand(16, int(ids.max())+1, generator=gen).cuda() < .7
    changes[:, :2] = True
    for j,name in enumerate(test):
        original,_ = render(scene,views[name],k)
        truth = tensor(np.array(Image.open(data/'images'/name).convert('RGB')))
        variants = {'static':torch.ones_like(ids,dtype=torch.bool),'switch':changes[j%16][ids]}
        if 355 <= int(name[:6]) <= 525:
            variants['suv'] = ids<257
        for state, on in variants.items():
            target = original if state=='static' else render(scene,views[name],k,on)[0]
            region = torch.ones_like(target[...,0],dtype=torch.bool) if state=='static' else (
                target.float()-original).abs().amax(2) >= 15
            pixels = int(region.sum())
            if pixels < 128:
                continue
            for key,(mask,op) in cases.items():
                result = render(dict(scene,opacities=op),views[name],k,mask & on)[0]
                err = ((result.float()-target)/255).square().mean(2)
                rows.append(dict(image=name,state=state,method=key,pixels=pixels,
                                 sse=float(err[region].sum()),
                                 gt_db=psnr(float(((truth-result)/255).square().mean())) if state=='static' else ''))
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    timing.update(eval_s=perf_counter()-t,wall_s=perf_counter()-start,verification=proof)
    (out/'summary.json').write_text(json.dumps(timing,indent=2))
    print(timing)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
