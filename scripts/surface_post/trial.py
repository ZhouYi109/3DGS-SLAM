"""Fixed-budget global splats. Train only on E057 keys, score on disjoint views."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from lpipsPyTorch import LPIPS
from utils.image_utils import ImageMetrics
from bench import WH, RUN, clock, gpu, path, read, stats, geometry
from surface import compress, observations
from project import load_rgb


def take(file):
    return torch.load(file,weights_only=True,map_location='cuda')


def render(p,views,k,w,h,near):
    return rasterization(means=p['xyz'],quats=p['quat'],scales=p['scale'],
        opacities=p['opacity'],colors=p['rgb'],viewmats=views,Ks=k.expand(len(views),-1,-1).contiguous(),
        width=w,height=h,near_plane=near,eps2d=.01,packed=True,render_mode='RGB+ED')[:2]


def log_moments(p,views,k,w,h):
    # Penalise a whole depth distribution, not just the difference of two means.
    z = views[:,2,:3] @ p['xyz'].T + views[:,2,3:4]
    logz = z.clamp_min(.35).log() - 2
    c = torch.cat([p['rgb'][None].expand(len(views),-1,-1),
                   logz[:,:,None],logz.square()[:,:,None]],2)
    return rasterization(means=p['xyz'],quats=p['quat'],scales=p['scale'],
        opacities=p['opacity'],colors=c,viewmats=views,Ks=k.expand(len(views),-1,-1).contiguous(),
        width=w,height=h,near_plane=.35,eps2d=.01,packed=True,render_mode='RGB')[:2]


def relax(model,data,steps,source):
    # Positions on supported sheets and all crease frames are kept on the fitted surface.
    x,q,s,col = [model[k] for k in ('xyz','quat','scale','rgb')]
    fixed,edge = model['fixed'],model['locked']
    delta = torch.zeros_like(x,requires_grad=True)
    logscale = torch.zeros_like(s,requires_grad=True)
    color = col.clone().requires_grad_()
    logit = torch.logit(model['opacity']).requires_grad_()
    variables = [delta,logscale,color,logit]
    rates = [.075,.067,.043,.19] if not data.get('soft') else [.095,.084,.06,.29]
    optim = torch.optim.Adam([dict(params=[p],lr=r) for p,r in zip(variables,rates)],
                             eps=1e-12,fused=True)
    target = (data['photo'] if source=='photo' else data['pred'][...,:3]).float()
    prior = data['pred'][...,3:].float()
    obs = torch.cat([target,prior],dim=3)
    half = F.avg_pool2d(obs.permute(0,3,1,2),2).permute(0,2,3,1)
    order = torch.cat([torch.randperm(len(obs),device=x.device)
                       for _ in range(1+steps*3//len(obs))])
    # Freeze the direction across each crease, and leave no free normal-axis scale.
    freedom = torch.stack([~edge,~edge,~fixed],1).float()
    v = q[:,1:]
    def unpack():
        fac = logscale.clamp(-1.9,1.1)*freedom
        factors = fac.exp()
        t = torch.tanh(delta)*freedom*s*1.4
        b = 2*torch.linalg.cross(v,t)
        moved = x+t+q[:,:1]*b+torch.linalg.cross(v,b)
        size = s*factors
        if 'limit' in model:
            size = torch.minimum(size,model['limit'])
        # Normal bandwidth cannot exceed 12 percent of either tangent on a fitted sheet.
        thick = torch.where(fixed,torch.minimum(size[:,2],.12*torch.minimum(size[:,0],size[:,1])),size[:,2])
        return dict(xyz=moved,scale=torch.cat([size[:,:2],thick[:,None]],1),
                    quat=q,opacity=logit.sigmoid(),rgb=color.clamp(-.08,1.08))
    k = data['k'][None]
    small_k = k.clone()
    small_k[:,:2] *= .5
    for j in range(steps):
        if j in (int(steps*.55),int(steps*.83)):
            for group in optim.param_groups:
                group['lr'] *= .36
        reduced = j < steps//3
        idx = order[3*j:3*j+3]
        gt = (half if reduced else obs)[idx]
        p = unpack()
        args = p,data['views'][idx],small_k if reduced else k,gt.shape[2],gt.shape[1]
        pred,alpha = log_moments(*args) if data['moments'] else render(*args,.35)
        loss = (pred[...,:3]-gt[...,:3]).abs().mean()
        depth,conf = gt[...,3],gt[...,4]
        dz = (pred[...,3]-depth).abs()/(depth+.15)
        if data['moments']:
            z = depth.clamp_min(.35).log()-2
            err = pred[...,4]-2*z*pred[...,3]+alpha[...,0]*z.square()
            penalty = torch.sqrt(err.clamp_min(0)/(alpha[...,0]+1e-4)+.0004)
            loss = loss+.23*(penalty*(conf>.92)).mean()+.11*(1-alpha).mean()
        elif 'limit' in model:
            if data.get('soft'):
                loss = loss+.21*(torch.log1p(dz)*(conf>.9)).mean()+.11*(1-alpha).mean()
            else:
                loss = loss+.25*(torch.log1p(dz)*(conf>.9)).mean()+.04*(1-alpha).mean()
        else:
            loss = loss+.12*(dz.clamp_max(.35)*(conf>.9)).mean()+.045*(1-alpha).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    with torch.no_grad():
        final = unpack()
        return {**final,'locked':edge,'fixed':fixed}


@torch.no_grad()
def evaluate(model,out,data):
    lp = LPIPS().cuda().eval()
    plan,keys,names,cams,k,near = read()
    assert keys==data['names']
    views,intrinsic = gpu(np.linalg.inv(cams[len(keys):])),gpu(k)[None]
    lidar = take(path('E086')/'lidar.pt')
    ref = take(path('E086')/'E072.pt')
    start = clock()
    rows,depths = [],[]
    for left in range(0,len(names),32):
        frames = names[left:left+32]
        truth = load_rgb(frames).mul(255).round().byte()
        result = ImageMetrics(lp)
        for j,frame in enumerate(frames):
            i = left+j
            pred,a = render(model,views[i:i+1],intrinsic,*WH,near[i])
            rgb = pred[0,:,:,:3].clamp(0,1).mul(255).round().byte()
            result.add([(rgb.permute(2,0,1),truth[j].permute(2,0,1))])
            depths.append(geometry(pred[0,:,:,3],a[0,:,:,0],lidar[i]))
            rows.append(dict(image=frame))
            if i in (0,170,305,511,801):
                from PIL import Image
                Image.fromarray(rgb.cpu().numpy()).save(out/frame)
        for key,v in result.per_view_scores().items():
            for r,val in zip(rows[left:],v.tolist(),strict=True):
                r[key]=val
    probe = torch.cat(depths)
    assert len(rows)==992 and torch.isfinite(probe).all()
    torch.save(probe.cpu(),out/'depth.pt')
    with (out/'metrics.csv').open('w',newline='') as f:
        wr = csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return dict(test_s=clock()-start,tests=len(rows),geometry=stats(probe),
                paired_reference=stats(probe,ref),**{k:float(np.mean([r[k] for r in rows]))
                for k in ['PSNR','SSIM','LPIPS']})


def main(exp,mode,count,steps,source,guard,soft,moments,balance):
    start = clock()
    out = path(exp)
    data = take(path('E087')/'rays.pt')
    soft = soft or balance
    data['soft'] = soft
    data['balance'] = balance
    data['moments'] = moments
    guard = guard or soft
    p = json.loads((path('E087')/'prepare.json').read_text())
    torch.manual_seed(711)
    t = clock()
    obs = observations(data)
    model,details = compress(obs,count,mode,data if guard else None)
    if guard:
        from guard import constrain
        details.update(constrain(model,data))
    built = clock()
    del obs
    if steps:
        model = relax(model,data,steps,source)
    end = clock()
    print('built',exp,details,built-t,end-built,flush=True)
    assert all(torch.isfinite(v).all() for v in model.values())
    torch.save({k:v.cpu() for k,v in model.items()},out/'map.pt')
    # All test data are read only after freezing the final output.
    result = evaluate(model,out,data)
    summary = dict(mode=mode,source=source,guard=guard,soft=soft,balance=balance,moments=moments,steps=steps,keys=len(data['names']),count=count,
            projected_s=p['project_s'],geometry_s=built-t,refine_s=end-built,build_s=end-t,
            cache_load_s=t-start,wall_s=clock()-start,details=details,**result)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(exp,summary,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    a = argparse.ArgumentParser()
    a.add_argument('exp')
    a.add_argument('mode',choices=['voxel','sheet','paired','spectral','checked','hinge','flat','linked','verified'])
    a.add_argument('count',type=int)
    a.add_argument('steps',type=int)
    a.add_argument('source',choices=['photo','teacher'])
    a.add_argument('--guard',action='store_true')
    a.add_argument('--soft',action='store_true')
    a.add_argument('--moments',action='store_true')
    a.add_argument('--balance',action='store_true')
    main(**vars(a.parse_args()))
