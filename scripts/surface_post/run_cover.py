"""Evaluate a fixed budget of surface cells, without per-region rules."""
import argparse
import json
import torch
from bench import path,clock
from trial import take,evaluate,render,log_moments
from cover import evidence,quantize,anchor,multiscale


def structure(x,y):
    # Block SSIM as a low-cost training proxy. Evaluation uses the original metric.
    packed = torch.cat([x,y,x.square(),y.square(),x*y],-1)
    pooled = torch.nn.functional.avg_pool2d(packed.permute(0,3,1,2),4)
    u,v,xx,yy,xy = pooled.chunk(5,1)
    luminance = (2*u*v+.0001)/(u.square()+v.square()+.0001)
    contrast = (2*(xy-u*v)+.0009)/(xx-u.square()+yy-v.square()+.0009)
    return 1-(luminance*contrast).mean()


def optimize(model,d,z,a,steps,mode,weight,disk,patch,bank=None):
    x,s,q = [model[key] for key in ('xyz','scale','quat')]
    delta = torch.zeros_like(x,requires_grad=True)
    logs = torch.zeros_like(s,requires_grad=True)
    color = model['rgb'].clone().requires_grad_()
    opacity = torch.logit(model['opacity']).requires_grad_()
    variables = [delta,logs,color,opacity]
    if disk:
        rotation = q.clone().requires_grad_()
        variables.append(rotation)
    optim = torch.optim.Adam([dict(params=[p],lr=r) for p,r in zip(variables,[.08,.08,.06,.26,.022])],
                             eps=1e-12,fused=True)
    obs = torch.cat([d['photo'].float(),z[...,None],a[...,None]],3)
    order = torch.cat([torch.randperm(len(obs),device=x.device) for _ in range(1+steps*3//len(obs))])
    v = q[:,1:]
    bound = model.get('anchored')
    if bound is not None:
        origin,n,eps = model['reference']
    def unpack():
        t = torch.tanh(delta)*s*1.6
        if bound is not None:
            t = torch.cat([t[:,:2],torch.where(bound,t[:,2:].clamp(-eps/3,eps/3),t[:,2:])],1)
        b = 2*torch.linalg.cross(v,t)
        pos = x+t+q[:,:1]*b+torch.linalg.cross(v,b)
        size = s*logs.clamp(-2.3,1.3).exp()
        axes = q
        if disk:
            tangent = size[:,:2]
            size = torch.cat([tangent,.06*tangent.amin(1,keepdim=True)],1)
            axes = torch.nn.functional.normalize(rotation,dim=1)
            if bound is not None:
                axes = torch.where(bound,q,axes)
                thickness = torch.where(bound,size[:,2:].clamp_max(2*eps/9),size[:,2:])
                size = torch.cat([tangent,thickness],1)
        return dict(xyz=pos,scale=size,quat=axes,opacity=opacity.sigmoid(),rgb=color.clamp(-.08,1.08))
    def objective(pred,alpha,gt):
        target,conf = gt[...,3],gt[...,4]
        if mode=='spread':
            l = target.clamp_min(.35).log()-2
            # Unnormalized expected squared log range discrepancy of the
            # composited density, penalizing both offset and mixed layers.
            variance = pred[...,4]-2*l*pred[...,3]+alpha[...,0]*l.square()
            error = torch.sqrt(variance.clamp_min(0)+.0001)
        else:
            error = torch.log1p((pred[...,3]-target).abs()/(target+.15))
        photo = (pred[...,:3]-gt[...,:3]).abs().mean()
        if patch:
            photo = (1-patch)*photo+patch*structure(pred[...,:3],gt[...,:3])
        return photo+weight*(error*conf).mean()+.11*(1-alpha).mean()
    continuous = bank is not None and bank['continuous']
    if continuous:
        from exchange import refresh,coverage_loss
    rounds = [] if bank is None else [int(steps*t) for t in (.36,.61)[:bank['rounds']]]
    for i in range(steps):
        if i in rounds:
            from exchange import exchange
            with torch.no_grad():
                exchange(bank,unpack(),model,d,obs,objective,variables,optim,rounds.index(i))
        if i in (int(steps*.55),int(steps*.83)):
            for group in optim.param_groups:
                group['lr'] *= .36
        idx = order[3*i:3*i+3]
        gt = obs[idx]
        args = unpack(),d['views'][idx],d['k'][None],gt.shape[2],gt.shape[1]
        if continuous and i in (0,int(steps*.36),int(steps*.61)):
            refresh(bank,args[0])
        pred,alpha = log_moments(*args) if mode=='spread' else render(*args,.35)
        loss = objective(pred,alpha,gt)
        if continuous and i%4==0:
            loss = loss+4*bank['surface']*coverage_loss(bank,args[0])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    with torch.no_grad():
        return unpack()


def main(exp,count,steps,mode,weight,iterations,visual,disk,patch,epsilon,grid,cold,
         rounds=0,fraction=.20,probe=.04,random=False,retention=1.,pricing='slope',surface=0.,continuous=False,footprint=False):
    start = clock()
    out = path(exp)
    if (out/'summary.json').exists():
        raise FileExistsError(exp)
    torch.manual_seed(711)
    assert not epsilon or (disk and not visual and epsilon>0)
    assert not grid or epsilon
    preparation = {}
    if cold:
        from project import project
        from evidence import collect,project_hits
        d,preparation = project(in_memory=True)
        hits = None
        if not visual:
            t = clock()
            points = collect(d)
            depth = project_hits(points,d['views'],d['k'],*d['pred'].shape[1:3])
            hits = dict(depth=depth,names=d['names'],points=points)
            preparation['laser_s'] = clock()-t
    else:
        d = take(path('E087')/'rays.pt')
        hits = None if visual else take(path('E136')/'hits.pt')
    if hits is not None:
        assert d['names']==hits['names']
    loaded = clock()
    z,a = evidence(d['pred'],None if visual else hits['depth'])
    fused = clock()
    bank = None
    if rounds or continuous:
        assert grid and mode=='spread' and 0<fraction<1 and .004<probe<1 and 0<retention<=1
        assert not continuous or surface>0
        bank = dict(points=hits['points'],epsilon=epsilon,rounds=rounds,
                    fraction=fraction,probe=probe,random=random,retention=retention,pricing=pricing,
                    surface=surface,continuous=continuous,footprint=footprint,history=[])
    model,details = quantize(d,z,a,count,iterations,bank if rounds else None)
    if epsilon:
        details['anchored'] = (multiscale if grid else anchor)(model,hits['points'],epsilon)
    built = clock()
    print('init',exp,details,fused-loaded,built-fused,flush=True)
    final = optimize(model,d,z,a,steps,mode,weight,disk,patch,bank)
    end = clock()
    assert all(torch.isfinite(v).all() for v in final.values())
    if bank:
        details['exchange'] = {k:v for k,v in bank.items() if k not in ('points','candidates','samples','neighbors')}
        details['final_anchored'] = int(model['anchored'].sum())
    if epsilon:
        origin,n,eps = model['reference']
        shift = ((final['xyz']-origin)*n).sum(1).abs()
        extent = shift+3*final['scale'][:,2]
        details['max_chart_extent'] = float(extent[model['anchored'][:,0]].max())
        assert details['max_chart_extent']<=eps+2e-5
    torch.save({k:v.cpu() for k,v in final.items()},out/'map.pt')
    print('optimization',end-built,flush=True)
    result = evaluate(final,out,d)
    summary = dict(mode=mode,visual=visual,steps=steps,iterations=iterations,weight=weight,disk=disk,patch=patch,epsilon=epsilon,grid=grid,keys=len(d['names']),
                   count=count,cold=cold,prepare=preparation,input_s=loaded-start,field_s=fused-loaded,geometry_s=built-fused,
                   refine_s=end-built,build_s=end-loaded,from_input_s=end-start,wall_s=clock()-start,details=details,**result)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(exp,summary,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument('exp')
    p.add_argument('count',type=int)
    p.add_argument('--steps',type=int,default=1100)
    p.add_argument('--mode',choices=['spread','mean'],default='spread')
    p.add_argument('--weight',type=float,default=.21)
    p.add_argument('--iterations',type=int,default=1)
    p.add_argument('--visual',action='store_true')
    p.add_argument('--disk',action='store_true')
    p.add_argument('--patch',type=float,default=0)
    p.add_argument('--epsilon',type=float,default=0,help='local plane tolerance in metres')
    p.add_argument('--grid',action='store_true')
    p.add_argument('--cold',action='store_true',help='prepare input rays and scan projections in memory')
    p.add_argument('--rounds',type=int,default=0,choices=[0,1,2])
    p.add_argument('--fraction',type=float,default=.20)
    p.add_argument('--probe',type=float,default=.04)
    p.add_argument('--retention',type=float,default=1.)
    p.add_argument('--pricing',choices=['slope','mass'],default='slope')
    p.add_argument('--surface',type=float,default=0.)
    p.add_argument('--continuous',action='store_true')
    p.add_argument('--footprint',action='store_true')
    p.add_argument('--random',action='store_true',help='random admission order control')
    main(**vars(p.parse_args()))
