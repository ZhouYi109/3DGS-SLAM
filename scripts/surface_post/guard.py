"""Front-space constraints using only training rays, with no source choice at test time."""
import torch


@torch.no_grad()
def inspect(x,data):
    view,k = data['views'],data['k']
    pred = data['pred']
    depth = pred[...,3:].contiguous()
    _,h,w,_ = depth.shape
    votes,conflicts,limit = [],[],[]
    for p in x.split(32000):
        cam = torch.bmm(p[None].expand(len(view),-1,-1),view[:,:3,:3].transpose(1,2))+view[:,None,:3,3]
        a,b,z = cam.unbind(2)
        u,v = k[0,0]*a/z+k[0,2],k[1,1]*b/z+k[1,2]
        inside = (u>=0)&(v>=0)&(u<w)&(v<h)&(z>.25)
        frame = torch.arange(len(view),device=x.device)[:,None]
        da = depth[frame,v.long().clamp(0,h-1),u.long().clamp(0,w-1)]
        ok = inside & (da[...,1]>.88)
        delta = (da[...,0].float()-z)/(.045+.028*z.abs())
        same = (ok/(1+delta.square())).sum(0)
        free = (ok*((delta-1.25)/2).clamp(0,1)).sum(0)
        votes.append(same)
        conflicts.append(free)
        in_margin = (u>-w*.2)&(u<w*1.2)&(v>-h*.25)&(v<h*1.25)&(z>.18)
        near = torch.where(in_margin,z,200.).amin(0)
        r = torch.minimum(near*.024,cam.square().sum(2).amin(0).sqrt()*.055)
        limit.append(r.clamp(.004,.6))
    return torch.cat(votes),torch.cat(conflicts),torch.cat(limit)


def priority_factor(x,data):
    agree,bad,_ = inspect(x,data)
    if data.get('soft'):
        # A few unoccluded views should not veto a surface with independent support.
        # Do suppress points that intrude well inside the free space of many cameras.
        frac = bad/(1.5+agree)
        if data.get('balance'):
            return (.8+agree.clamp_max(6).sqrt())/(1+.5*bad+3*frac).pow(1.65)
        return (.35+agree.clamp_max(6).sqrt())/(1+3*frac.square())
    return (agree.clamp(.01,20).pow(.35) / (1+bad*1.5).square()) * ((agree>.55)&(bad<.45*agree+.6))


def constrain(model,data):
    xyz = model['xyz']
    agree,bad,r = inspect(xyz,data)
    if data.get('soft'):
        r = ((3 if data.get('balance') else 4)*r).clamp_max(1.)
    # Never broaden the fitted shape, including across the crease.
    model['scale'] = torch.minimum(model['scale'],r[:,None])
    model['limit'] = r[:,None]
    model['opacity'] = (.68/(1+bad)).clamp(.008,.68)
    if data.get('soft'):
        model['opacity'] = (.65/(1+2*bad/(agree+1))).clamp(.008,.65)
    return dict(conflict=int((bad>agree*.45+.6).sum()),median_cap=float(r.median()))
