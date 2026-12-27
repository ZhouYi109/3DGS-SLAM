"""Evidence-driven surface quantization. Geometry has no edge labels or quotas."""
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from surface import eigen, frame, quat, voxel, total, average, dot
from guard import inspect


@torch.no_grad()
def evidence(pred,hits):
    z,a = pred[...,3].float(),pred[...,4].float()
    if hits is None:
        return z,a
    # Estimate a front layer in a common angular footprint. Returns behind it
    # lose influence continuously. Zero evidence leaves the map estimate intact.
    fields = []
    for laser,prior,alpha in zip(hits.split(24),z.split(24),a.split(24)):
        close = -F.max_pool2d(-laser,5,1,2)
        values = F.unfold(laser[:,None],5,padding=2).view(len(laser),25,*laser.shape[1:])
        ok = (values>0)&values.isfinite()
        clean = torch.where(ok,values,0)
        w = ok.float()/(1+((clean/close[:,None]-1)/.045).square()).square()
        mass = w.sum(1)
        depth = (w*clean).sum(1)/mass.clamp_min(1e-6)
        # Prior and laser vote on the same layer. Penalize possible occlusions
        # if a far return lies behind a nearer image-derived estimate.
        dz = (depth-prior)/(.05+.04*prior)
        support = mass/(1+dz.relu().square())
        gain = support/(support+1.5)
        fields.append(torch.lerp(prior,depth,gain))
    return torch.cat(fields),a


def rays(d,z,a,stride=4,with_photo=False):
    b,h,w = z.shape
    t,v,u = torch.meshgrid(torch.arange(b,device=z.device),torch.arange(3,h-4,stride,device=z.device),
                           torch.arange(3,w-4,stride,device=z.device),indexing='ij')
    t,v,u = (x.flatten() for x in (t,v,u))
    u = u+t%stride
    v = v+(t//stride)%stride
    k,V = d['k'],d['views']
    dist = z[t,v,u]
    cam = torch.stack([(u+.5-k[0,2])*dist/k[0,0],(v+.5-k[1,2])*dist/k[1,1],dist],1)
    world = torch.bmm((cam-V[t,:3,3]).view(b,-1,3),V[:,:3,:3]).reshape(-1,3)
    ok = (dist>1)&(dist<105)&(a[t,v,u]>.78)
    result = world[ok],d['pred'][t[ok],v[ok],u[ok],:3].float().clamp(0,1),dist[ok,None]
    if with_photo:
        return (*result,d['photo'][t[ok],v[ok],u[ok]].float())
    return result


def nearest(x,centers,k):
    dist,idx = cKDTree(centers.cpu().numpy()).query(x.cpu().numpy(),k=k,workers=4)
    return x.new_tensor(dist),torch.as_tensor(idx,device=x.device)


def fit(x,c,w,g,centers,colors,radius):
    # A single weighted local surface fit controls the axes and centre.
    m = len(centers)
    mass = total(w,g,m)
    mean = torch.where(mass>0,average(x,w,g,m),centers)
    rgb = torch.where(mass>0,average(c,w,g,m),colors)
    dx = x-mean[g]
    cov = average((dx[:,:,None]*dx[:,None,:]).flatten(1),w,g,m).view(-1,3,3)
    values,vectors = eigen(cov)
    n = vectors[:,:,0]
    # Degenerate/small cells have weak planarity, approaching isotropic support.
    strength = ((values[:,1:2]-values[:,:1])/(values[:,1:2]+(.07*radius).square())).clamp(0,1)
    return mean,rgb,n,strength


@torch.no_grad()
def quantize(d,z,a,count,iterations,bank=None):
    (x,c,dist,*photos) = rays(d,z,a,with_photo=bank is not None)
    # Preaggregate well below the camera footprint of most output splats.
    key,g = torch.unique(voxel(x,.032),return_inverse=True)
    m = len(key)
    weight = torch.ones_like(dist)
    sites = average(x,weight,g,m)
    colors = average(c,weight,g,m)
    mass = total(weight,g,m)
    field = dict(views=d['views'],k=d['k'],pred=torch.cat([d['pred'][...,:3],torch.stack([z,a],-1).half()],-1))
    support,conflicts,_ = inspect(sites,field)
    reliability = (support+.1)/(support+.1+conflicts)
    priority = mass[:,0].pow(.82)*reliability.square()
    idx = (priority/torch.empty_like(priority).exponential_()).topk(count,sorted=False).indices
    centers,rgb = sites[idx],colors[idx]
    # Approximate Lloyd assignment, restricted to nearby candidates. A tangent
    # displacement has a smaller cost than equal displacement off the sheet.
    nearest_dist,nb = nearest(sites,centers,6)
    radius = nearest_dist[idx,1:4].mean(1,keepdim=True).clamp(.012,.85)
    assignment = nb[:,0]
    for i in range(iterations+1):
        r = radius[assignment]
        robust = 1/(1+((sites-centers[assignment])/r).square().sum(1,keepdim=True))
        centers,rgb,n,confidence = fit(sites,colors,priority[:,None]*robust,assignment,centers,rgb,radius)
        if i<iterations:
            delta = sites[:,None]-centers[nb]
            perp = dot(delta,n[nb])
            cost = dot(delta,delta)+15*perp.square()*confidence[nb]
            assignment = nb.gather(1,cost[:,:,0].argmin(1,keepdim=True))[:,0]
    u,v = frame(n)
    q = quat(torch.stack([u,v,n],2))
    agree,bad,limit = inspect(centers,field)
    size = torch.minimum(.73*radius,limit[:,None])
    scale = torch.cat([size,size,size*(1-.94*confidence)],1)
    model = dict(xyz=centers,rgb=rgb,scale=scale,quat=q,
                 opacity=(.68/(1+bad/(agree+1))).clamp(.01,.68))
    if bank is not None:
        # Preserve the original sampling and optimizer random stream.
        generator = torch.Generator(device=x.device).manual_seed(932)
        priority[idx] = 0
        u = torch.empty_like(priority).exponential_(generator=generator)
        pool = (priority/u).topk(min(len(sites)-count,bank['rounds']*count),sorted=False).indices
        pool = pool[torch.randperm(len(pool),device=x.device,generator=generator)]
        avg_photo = average(photos[0],weight,g,m)
        footprint = average(dist,weight,g,m)[pool]*3/d['k'][0,0]
        thickness = footprint*.06
        bank['candidates'] = dict(xyz=sites[pool],rgb=avg_photo[pool],
            quat=q[assignment[pool]],scale=torch.cat([footprint,footprint,thickness],1))
    return model,dict(rays=len(x),sites=m,mean_planarity=float(confidence.mean()))


@torch.no_grad()
def anchor(model,points,epsilon):
    """Fit finite local charts from independent sensor observations.

    A supported disk spends one third of epsilon on centre displacement
    and two thirds on its 3-sigma normal extent. No region labels.
    """
    x = model['xyz']
    dist,idx = nearest(x,points,32)
    neighborhood = points[idx]
    origin = neighborhood.mean(1)
    dx = neighborhood-origin[:,None]
    lam,basis = eigen(dx.transpose(1,2)@dx/32)
    n = basis[:,:,0]
    # Require a locally resolved 2-D patch with bounded orthogonal noise
    # and a centre within the surface sample neighbourhood.
    valid = ((lam[:,0] < (epsilon/2)**2)&(lam[:,0] < .1*lam[:,1])&
             (lam[:,1]>.1*lam[:,2])&(dist[:,0]<3*lam[:,1].sqrt())&
             (dist[:,-1]<20*epsilon))[:,None]
    return constrain(model,origin,n,valid,epsilon)


def constrain(model,origin,n,valid,epsilon):
    x = model['xyz']
    u,v = frame(n)
    model['xyz'] = torch.where(valid,x-n*dot(x-origin,n),x)
    model['quat'] = torch.where(valid,quat(torch.stack([u,v,n],2)),model['quat'])
    model['anchored'] = valid
    model['reference'] = (origin,n,epsilon)
    return int(valid.sum())


@torch.no_grad()
def multiscale(model,points,epsilon):
    """Choose the widest resolved planar support consistent with one noise scale."""
    x = model['xyz']
    valid = torch.zeros_like(x[:,:1],dtype=torch.bool)
    origin,n = x.clone(),torch.zeros_like(x)
    n[:,2] = 1
    # Work in the local cell for stable single-precision second moments.
    for side in (.12,.24,.48,.96):
        key,ids,count = torch.unique(voxel(points,side),return_inverse=True,return_counts=True)
        code = voxel(x,side)
        j = torch.searchsorted(key,code).clamp_max(len(key)-1)
        query = (key[j]==code)&(count[j]>=12)
        active,idx = torch.unique(j[query],return_inverse=True)
        if not len(active):
            continue
        local = points-side*torch.floor(points/side)
        center = total(local,ids,len(key))/count[:,None]
        dx = local-center[ids]
        cov = total((dx[:,:,None]*dx[:,None,:]).flatten(1),ids,len(key))
        lam,basis = eigen((cov[active]/count[active,None]).reshape(-1,3,3))
        resolved = (lam[:,0]<(epsilon/2)**2)&(lam[:,0]<.1*lam[:,1])&(lam[:,1]>.1*lam[:,2])
        plane = basis[idx,:,0]
        anchor_point = center[j[query]]+side*torch.floor(x[query]/side)
        delta = x[query]-anchor_point
        keep = resolved[idx,None] & (dot(delta,plane).abs()<3*epsilon)
        keep &= dot(delta,delta)<16*lam[idx,2:3]
        origin[query] = torch.where(keep,anchor_point,origin[query])
        n[query] = torch.where(keep,plane,n[query])
        valid[query] |= keep
    return constrain(model,origin,n,valid,epsilon)
