"""Compare estimates of local edits on E069 against finite, cross-view renders."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from gsplat import rasterization
from gsplat.cuda._wrapper import fully_fused_projection
from bench import BASE, DATA, RUN, WH, clock, load_scans, samples
from trial import take


SIZE = 24
MIN_ALPHA = 1/255


class World:
    def __init__(self, p):
        self.p = p
        self.xyz = p[:,:3].contiguous()
        self.r = p[:,7:10].amax(1)*6

    def project(self, v, k, near):
        w,h = WH
        fx,fy,cx,cy = k[0,0,0],k[0,1,1],k[0,0,2],k[0,1,2]
        zero = torch.zeros_like(fx)
        dirs = torch.stack([fx,zero,cx+8,-fx,zero,w-cx+8,
                            zero,fy,cy+8,zero,-fy,h-cy+8]).reshape(4,3)
        space = (torch.nn.functional.normalize(dirs,dim=1)@v[0,:3,:3]).T
        constant = torch.nn.functional.normalize(dirs,dim=1)@v[0,:3,3]
        keep = (self.xyz@space+constant >= -self.r[:,None]).all(1)
        ids = torch.where(keep)[0]
        parts = []
        for chunk in ids.split(750000):
            p = self.p[chunk]
            _, _, rows, radii, xy, depth, conics, _ = fully_fused_projection(
                p[:,:3].contiguous(), None, p[:,3:7].contiguous(), p[:,7:10].contiguous(),
                v,k,w,h,eps2d=.01,near_plane=near,packed=True,
                opacities=p[:,10].contiguous())
            parts.append((chunk[rows],radii,xy,depth,conics))
        return tuple(torch.cat(a) for a in zip(*parts))

    def crop(self, projection, left, top):
        ids, radius, xy, depth, conics = projection
        if radius.ndim==1:
            radius = radius[:,None]
        offset = xy.new_tensor([left,top])
        rel = xy-offset
        valid = ((rel+radius+4 >= 0)&(rel-radius-4 < SIZE)).all(1)
        order = depth[valid].argsort(stable=True)
        return tuple(t[valid][order] for t in (ids,rel,depth,conics))


def rgba_inputs(p):
    rgb = (p[:,11:]*.28209479177387814+.5).clamp_min(0)
    return dict(means=p[:,:3].contiguous(), quats=p[:,3:7].contiguous(),
                scales=p[:,7:10].contiguous(), opacities=p[:,10].contiguous(),colors=rgb.contiguous())


def patch_settings(d,hits,idx,point):
    v = d['views'][idx:idx+1]
    k = d['k'][None].clone()
    cam = v[0,:3,:3]@point+v[0,:3,3]
    z = float(cam[2])
    uv = k[0,0,0]*cam[:2]/cam[2]+k[0,:2,2]
    left,top = map(int,uv)
    w,h = WH
    left -= SIZE//2
    top -= SIZE//2
    if not (1<z<40 and 0<=left<=w-SIZE and 0<=top<=h-SIZE):
        return None
    k[0,0,2] -= left
    k[0,1,2] -= top
    bounds = top,top+SIZE,left,left+SIZE
    truth = hits[idx,top:top+SIZE,left:left+SIZE]
    guide = d['pred'][idx,top:top+SIZE,left:left+SIZE,3].float()
    band = .04+.025*z
    mask = (truth-z).abs()<=band
    mask &= (guide-truth).abs()<.10+.04*z
    if int(mask.sum())<4:
        return None
    photo = d['photo'][idx,top:top+SIZE,left:left+SIZE].float().flatten(0,1)
    return v,k,bounds,photo,mask.flatten(),z,band,d['near'][idx]


def pixel_alpha(patch,p):
    ids,xy,z,conics = patch
    grid = torch.arange(SIZE,device=z.device,dtype=z.dtype)+.5
    y,x = torch.meshgrid(grid,grid,indexing='ij')
    dx,dy = (torch.stack([x,y],-1).view(-1,1,2)-xy).unbind(2)
    xx,xy,yy = conics.T
    sigma = .5*(xx*dx.square()+yy*dy.square())+xy*dx*dy
    weight = sigma.clamp_min(0).neg().exp()
    pixel = (weight*p[:,10]).clamp_max(.999)
    return weight,pixel


def candidate_ids(pixel,z,mask,target,band,rng):
    # Stratify by depth and edit type so the audit contains hard negatives.
    live = pixel.masked_fill(pixel<MIN_ALPHA,0)
    strength = live[mask].mean(0)
    rank = strength.argsort(descending=True)
    depth_class = (z>=target-band).long()+(z>target+band).long()
    out = []
    for region in range(3):
        group = rank[(depth_class[rank]==region)&(strength[rank]>.006)][:24].cpu().numpy()
        if len(group):
            group = rng.permutation(group)
            out.extend((int(i),-1,'delete',region) for i in group[:3])
        if len(group)>=2:
            for i,j in zip(group[:6:2],group[1:6:2]):
                keep,drop = sorted((int(i),int(j)),key=lambda x:float(strength[x]),reverse=True)
                out.append((drop,keep,'merge',region))
    return out


def modified_pair(p,drop,keep):
    # One surviving ellipsoid. Keep its pose and scale, blend colour and
    # combine peak opacity. Both estimators and exact renders use this edit.
    if keep < 0:
        return None
    old,new = p[drop],p[keep].clone()
    a,b = old[10],new[10]
    new[11:] = (old[11:]*a+new[11:]*b)/(a+b).clamp_min(1e-6)
    new[10] = 1-(1-a)*(1-b)
    return new


def predict(p,patch,setup,choices):
    _,_,_,photo,mask,z,band,_ = setup
    depth = patch[2]
    weight,pixel = pixel_alpha(patch,p)
    surface = (depth-z).abs()<=band
    rgb = rgba_inputs(p)['colors']
    with torch.enable_grad():
        opacity = p[:,10].detach().clone().requires_grad_()
        color = rgb.detach().clone().requires_grad_()
        a = (weight*opacity).clamp_max(.999)
        a = torch.where(pixel>=MIN_ALPHA,a,0)
        logt = torch.log1p(-a)
        last = logt.cumsum(1)
        t = (last-logt).exp()
        w = t*a
        pred = w@color
        color_loss = (pred-photo).abs().mean()
        hit = w[mask][:,surface].sum(1)
        interval = -torch.log(.01+.99*hit).mean()
        error = ((depth+.001)/(z+.001)).log().square()
        spread = ((w[mask]*error).sum(1)+last[mask,-1].exp()*.04).mean()
        color_slope,color_gradient = torch.autograd.grad(color_loss,(opacity,color),retain_graph=True)
        interval_slope = torch.autograd.grad(interval,opacity,retain_graph=True)[0]
        spread_slope = torch.autograd.grad(spread,opacity)[0]
    with torch.no_grad():
        totals = w.mean(0)
        surface_pixels = pixel[mask][:,surface]
        relevant = surface.nonzero().flatten()
        if len(relevant)>=3:
            best,order = surface_pixels.topk(3,dim=1)
            order = relevant[order]
        else:
            best,order = surface_pixels.sort(dim=1,descending=True)
            order = relevant[order]
        before = best[:,0] if len(relevant) else torch.zeros_like(hit)
        result = []
        for drop,keep,op,region in choices:
            state = modified_pair(p,drop,keep)
            dc = -color_slope[drop]*p[drop,10]
            di = -interval_slope[drop]*p[drop,10]
            ds = -spread_slope[drop]*p[drop,10]
            local = torch.where(order==drop,0,best)
            geo = local.amax(1) if len(relevant) else before
            if keep>=0:
                change = state[10]-p[keep,10]
                new_rgb = (state[11:]*.28209479177387814+.5).clamp_min(0)
                dc += color_slope[keep]*change+color_gradient[keep]@(new_rgb-rgb[keep])
                di += interval_slope[keep]*change
                ds += spread_slope[keep]*change
                if bool(surface[keep]):
                    geo = torch.maximum(geo,(state[10]*weight[mask,keep]).clamp_max(.999))
            result.append(dict(drop=drop,keep=keep,edit=op,region=region,
                               rgb=float(dc),interval=float(di),spread=float(ds),
                               footprint=float((before-geo).mean()),visible=float(totals[drop])))
        return result


def objective(p,setup):
    view,k,_,photo,mask,z,band,near = setup
    kw = dict(viewmats=view,Ks=k,width=SIZE,height=SIZE,near_plane=near,
              eps2d=.01,packed=True)
    rgb = rasterization(**rgba_inputs(p),**kw)[0][0].flatten(0,1)
    dep = (p[:,:3]@view[0,2,:3])+view[0,2,3]
    def prefix(value):
        chosen = p[dep<=value]
        if not len(chosen):
            return dep.new_zeros(SIZE**2)
        return rasterization(**rgba_inputs(chosen),**kw)[1].flatten()
    front = prefix(z-band)
    through = prefix(z+band)
    hit = (through-front).clamp(0,1)
    return torch.stack(((rgb-photo).abs().mean(),
                        -torch.log(.01+.99*hit[mask]).mean(),hit[mask].mean(),front[mask].mean()))


def iter_crops(world,d,hits,first,second,trials,rng):
    k = d['k'][None]
    cache = [world.project(d['views'][i:i+1],k,d['near'][i]) for i in (first,second)]
    pose = torch.linalg.inv(d['views'][first])
    y,x = torch.where(hits[first].isfinite())
    picks = rng.permutation(len(y))[:250]
    coord = torch.stack([x[picks],y[picks]],1)
    rays = (coord+.5-k[0,:2,2])/k[0,0,0]
    dep = hits[first,y[picks],x[picks]]
    cam = torch.cat([rays*dep[:,None],dep[:,None]],1)
    pts = cam@pose[:3,:3].T+pose[:3,3]
    finished = 0
    last = []
    for point in pts:
        if finished>=trials:
            break
        pair = [patch_settings(d,hits,i,point) for i in (first,second)]
        if any(a is None for a in pair):
            continue
        if any(float((point-s).norm())<.10 for s in last):
            continue
        crops = [world.crop(p,s[2][2],s[2][0]) for p,s in zip(cache,pair)]
        p = world.p[crops[0][0]]
        q = world.p[crops[1][0]]
        if max(len(p),len(q))>22000 or min(len(p),len(q))<3:
            continue
        t = clock()
        _,a = pixel_alpha(crops[0],p)
        choices = candidate_ids(a,crops[0][2],pair[0][4],pair[0][5],pair[0][6],rng)
        if not choices:
            continue
        yield finished,pair,crops,p,q,choices,a,clock()-t
        finished += 1
        last.append(point)


def run_pair(world,d,hits,first,second,trials,rng):
    rows = []
    cost_s = verify_s = 0.
    for finished,pair,crops,p,q,choices,_,dt in iter_crops(world,d,hits,first,second,trials,rng):
        t = clock()
        estimates = predict(p,crops[0],pair[0],choices)
        cost_s += dt+clock()-t
        t = clock()
        originals = [objective(x,s) for x,s in zip((p,q),pair)]
        same_id = {int(k):i for i,k in enumerate(crops[1][0].cpu().numpy())}
        ids = crops[0][0].cpu().numpy()
        for e in estimates:
            drop,keep = e['drop'],e['keep']
            new = modified_pair(p,drop,keep)
            delta = []
            for v,(pool,setup) in enumerate(zip((p,q),pair)):
                j = drop if v==0 else same_id.get(int(ids[drop]))
                l = keep if v==0 else (same_id.get(int(ids[keep])) if keep>=0 else None)
                changed = pool.clone()
                if j is not None:
                    changed[j,10]=0
                if new is not None and l is not None:
                    changed[l]=new
                err = objective(changed,setup)-originals[v]
                delta.extend(err.tolist())
            # The two exact deltas are measured regardless of proposal score.
            rows.append(dict(frame0=d['names'][first],frame1=d['names'][second],crop=finished,
                             hold_support=int(pair[1][4].sum()),**e,
                             fit_rgb=delta[0],fit_interval=delta[1],fit_hit=delta[2],fit_front=delta[3],
                             check_rgb=delta[4],check_interval=delta[5],check_hit=delta[6],check_front=delta[7]))
        verify_s += clock()-t
    return rows,cost_s,verify_s


def summarize(rows):
    score = {}
    predictors = ('footprint','visible','spread','interval')
    for side in ('fit','check'):
        for metric in ('interval','rgb'):
            for kind in ('all','delete','merge'):
                subset = [r for r in rows if (kind=='all' or r['edit']==kind)
                          and abs(r[side+'_'+metric])>1e-5]
                if not subset:
                    continue
                actual = np.array([r[side+'_'+metric] for r in subset])
                entry = {}
                for m in (*predictors,'rgb'):
                    value = np.array([r[m] for r in subset])
                    corr = spearmanr(value,actual).statistic if np.ptp(value)>0 else np.nan
                    entry[m] = float(corr) if np.isfinite(corr) else None
                score[side+'_'+metric+'_'+kind] = dict(n=len(actual),spearman=entry)
    # Estimate the first-hit change on the price view, then report the risk
    # among the safest quarter on the second view using the same edit pool.
    for metric in ('interval','rgb'):
        eligible = [r for r in rows if abs(r['check_'+metric])>1e-5]
        n = len(eligible)//4
        score['selected_'+metric] = {
            m:dict(n=n, harmful=float(np.mean([r['check_'+metric]>0 for r in short])),
                   mean_delta=float(np.mean([r['check_'+metric] for r in short])))
            for m in (*predictors,'rgb')
            if (short:=sorted(eligible,key=lambda r:r[m])[:n])
        }
    return score


def inputs(pair_count):
    d = take(Path('runs/E087/rays.pt'))
    plan = json.loads((BASE/'protocol.json').read_text())
    assert len(d['names'])==331 and d['names']==plan['keyframes']
    chosen = np.linspace(10,len(d['names'])-10,pair_count).round().astype(int)
    keys = sorted(set(chosen)|{int(i)+1 for i in chosen})
    names = [d['names'][i] for i in keys]
    scans = load_scans(DATA,Path('../FAST-LIVO2/runs'),set(names))
    poses = torch.linalg.inv(d['views']).cpu().numpy()
    k = d['k'].cpu().numpy()
    hits = d['pred'].new_full((len(d['names']),*WH[::-1]),float('inf'),dtype=torch.float32)
    for i in keys:
        hits[i] = torch.tensor(samples(scans[d['names'][i]],poses[i],k,WH),device='cuda')
    p = take(RUN/'E069/world.pt')
    return World(p),d,hits,chosen,len(keys)


@torch.no_grad()
def main(args):
    t = clock()
    out = Path('runs')/args.exp
    out.mkdir(parents=True,exist_ok=True)
    if (out/'edits.csv').exists():
        raise FileExistsError(out)
    world,d,hits,chosen,key_count = inputs(args.pairs)
    load_s = clock()-t
    rng = np.random.default_rng(188)
    rows = []
    prices = exact = 0.
    for first in chosen:
        batch,s,e = run_pair(world,d,hits,int(first),int(first)+1,args.crops,rng)
        prices += s
        exact += e
        rows.extend(batch)
        print(first,len(batch),round(s,3),round(e,3),flush=True)
    assert rows
    with (out/'edits.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(keys=key_count,pairs=args.pairs,crops=len({(r['frame0'],r['crop']) for r in rows}),
                  rows=len(rows),sources=len(world.p),setup_s=load_s,price_s=prices,verify_s=exact,
                  total_s=clock()-t,**summarize(rows))
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['fit_interval_all'],result['check_interval_all'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument('exp')
    p.add_argument('--pairs',type=int,default=24)
    p.add_argument('--crops',type=int,default=3)
    main(p.parse_args())
