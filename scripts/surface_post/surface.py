"""Ray evidence reduction and two independent half-plane charts at resolved creases."""
from itertools import product
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def dot(a,b):
    return (a*b).sum(-1,keepdim=True)


def unit(v):
    return F.normalize(v,dim=-1)


def voxel(x,h):
    a,b,c = (x/h).floor().long().unbind(1)
    return (a*65536+b)*65536+c


def total(v,ids,n):
    return v.new_zeros((n,)+v.shape[1:]).index_add_(0,ids,v)


def average(x,w,g,n):
    return total(x*w,g,n)/total(w,g,n).clamp_min(1e-8)


def eigen(cov):
    # CPU batched 3x3 eigh avoids the cuSOLVER small-matrix batch limit.
    val,vec = np.linalg.eigh(cov.cpu().numpy())
    return torch.from_numpy(val).to(cov),torch.from_numpy(vec).to(cov)


def observations(data,stride=4,with_pixels=False):
    p = data['pred']
    view,k = data['views'],data['k']
    b,h,w,_ = p.shape
    dev = p.device
    a,v,u = torch.meshgrid(torch.arange(b,device=dev),torch.arange(6,h-6,stride,device=dev),
                            torch.arange(6,w-6,stride,device=dev),indexing='ij')
    a,v,u = (i.flatten() for i in (a,v,u))
    u = u+a%stride
    v = v+(a//stride)%stride
    def ray(du,dv):
        z = p[a,v+dv,u+du,3].float()
        return torch.stack([(u+du+.5-k[0,2])/k[0,0]*z,
                            (v+dv+.5-k[1,2])/k[1,1]*z,z],1)
    c = ray(0,0)
    def deriv(i,j):
        # One-sided differences avoid bridging depth discontinuities.
        r,l = ray(i,j)-c,c-ray(-i,-j)
        return torch.where(dot(r,r)<dot(l,l),r,l)
    dx,dy = deriv(3,0),deriv(0,3)
    normal = unit(torch.linalg.cross(dx,dy))
    z = c[:,2:3]
    good = (z>1) & (z<105) & (p[a,v,u,4:5]>.78)
    rot = view[:,:3,:3]
    def world(t):
        return torch.bmm(t.view(b,-1,3),rot).view(-1,3)
    x = world(c-view[a,:3,3])
    n = world(normal)
    # Check free space and agreement in nearby source predictions, never test images.
    support = torch.zeros_like(z)
    conflicts = torch.zeros_like(z)
    for offset in (-6,-2,2,6):
        j = (a+offset).clamp(0,b-1)
        cam = (rot[j]@x.unsqueeze(2)).squeeze(2)+view[j,:3,3]
        t = cam[:,2]
        xx = (k[0,0]*cam[:,0]/t+k[0,2]).floor().long()
        yy = (k[1,1]*cam[:,1]/t+k[1,2]).floor().long()
        valid = (t>1)&(xx>=0)&(yy>=0)&(xx<w)&(yy<h)&(j!=a)
        ref = p[j,yy.clamp(0,h-1),xx.clamp(0,w-1),3:].float()
        valid &= ref[:,1]>.88
        diff = (ref[:,0]-t)/(.06+.045*t.abs())
        support[:,0] += valid/(1+diff.square())
        conflicts[:,0] += valid & (diff>1.5)
    weight = (.2+support)/(1+conflicts*2)
    take = (good & ((conflicts<=1)|(support>1.6)) & (dot(n,n)>.9)).flatten()
    # Retain only model colours here. Original RGB is optional for a separate relaxation.
    points = x[take],n[take],p[a,v,u,:3].float()[take].clamp(0,1),weight[take],z[take]
    if with_pixels:
        return *points, (a[take], v[take], u[take])
    return points


def charts(x,n,w,block=.54,spectral=False):
    # A local two-plane mixture. Initialise from orientation modes, then refit positions.
    keys,g = torch.unique(voxel(x,block),return_inverse=True)
    m = len(keys)
    dirs = unit(x.new_tensor([v for v in product((-1,0,1),repeat=3) if v>(0,0,0)]))
    mode = (n@dirs.T).abs().argmax(1)
    counts = total(w[:,0],g*len(dirs)+mode,m*len(dirs)).view(m,-1)
    a = dirs[counts.argmax(1)]
    other = counts*((a@dirs.T).abs()<.77)
    b = dirs[other.argmax(1)]
    if spectral:
        # Decompose the unoriented normal scatter. Two intersecting sheets produce
        # a second eigenvalue above the residual (third direction) noise floor.
        mat = total(w[:,:,None]*n[:,:,None]*n[:,None,:],g,m)
        eig,axes = eigen(mat)
        principal,second = axes[:,:,2],axes[:,:,1]
        q = (eig[:,1:2]/eig[:,2:3].clamp_min(1e-7)).clamp(.025,1.).sqrt()
        allow = (eig[:,1:2]>3*eig[:,:1]) & (eig[:,1:2]>.017*eig[:,2:3])
        # Two normal-space Lloyd steps re-center the imbalanced modes.
        f,h = unit(principal+q*second),unit(principal-q*second)
        for _ in range(3):
            u,v = dot(n,f[g]),dot(n,h[g])
            pocket = u.abs()>=v.abs()
            f = unit(total(w*pocket*n*u.sign(),g,m))
            h = unit(total(w*(~pocket)*n*v.sign(),g,m))
        a,b = torch.where(allow,f,a),torch.where(allow,h,b)
    dots = torch.cat([dot(n,a[g]),dot(n,b[g])],1).abs()
    side = (dots[:,1]>dots[:,0]).long()
    ids = 2*g+side
    base = average(x,w,g,m)
    local = x-base[g]
    weight = w*(dots.amax(1,keepdim=True)>.78)
    def fit(idx,weight):
        mass = total(weight,idx,m*2)
        center = average(local,weight,idx,2*m)
        q = local-center[idx]
        cov = total((q[:, :, None]*q[:, None, :])*weight[:,:,None],idx,m*2)
        val,vec = eigen(cov/mass.clamp_min(1e-7)[:,:,None])
        return center,vec[:,:,0],mass,val.clamp_min(0)
    center,norm,mass,val = fit(ids,weight)
    for _ in range(2):
        def residual(j):
            idx = 2*g+j
            d = dot(local-center[idx],norm[idx]).abs()
            score = d/.027 + 3*(1-dot(n,norm[idx]).abs())
            return score + 8*(mass[idx]<4)
        e0,e1 = residual(0),residual(1)
        side = (e1<e0).long().flatten()
        ids = 2*g+side
        weight = w/(1+torch.minimum(e0,e1).square())
        center,norm,mass,val = fit(ids,weight)
    center += base.repeat_interleave(2,0)
    good = (mass[:,0]>7)&(val[:,1]>.00042)&(val[:,0]<.13*val[:,1])&(val[:,0]<.001)
    a,b = norm[::2],norm[1::2]
    # Intersection line and two inward half-plane directions.
    line = unit(torch.linalg.cross(a,b))
    line *= torch.where(line.gather(1,line.abs().argmax(1,keepdim=True))<0,-1.,1.)
    cosine = dot(a,b)
    d1,d2 = dot(center[::2]-base,a),dot(center[1::2]-base,b)
    anchor = base+((d1-cosine*d2)*a+(d2-cosine*d1)*b)/(1-cosine.square()).clamp_min(.05)
    tangent = line.repeat_interleave(2,0)
    inward = unit(torch.linalg.cross(norm,tangent))
    inward *= torch.where(dot(inward,center-anchor.repeat_interleave(2,0))<0,-1.,1.)
    delta = x-anchor[g]
    dist = dot(delta,inward[ids])
    height = dot(x-center[ids],norm[ids])
    fit_ok = good[ids,None] & (height.abs()<.045) & (dot(n,norm[ids]).abs()>.74)
    ordinary = fit_ok.clone()
    if spectral:
        # Ambiguous contact samples are excluded from both colour estimates.
        gap = dot(n,norm[ids]).abs()-dot(n,norm[ids^1]).abs()
        fit_ok &= (gap>.035) | ~good[ids^1,None]
    side_w = w*fit_ok
    pos = total(side_w*(dist>.01),ids,2*m)
    neg = total(side_w*(dist<-.025),ids,2*m)
    close = total(side_w*((dist>0)&(dist<.09)),ids,2*m)
    half = good & (pos[:,0]>8) & (neg[:,0]<.14*pos[:,0]) & (close[:,0]>1.)
    wedge = half[::2] & half[1::2] & (cosine[:,0].abs()<(.92 if spectral else .80))
    if spectral in ('check','hybrid'):
        # Different offsets of one noisy normal family should not create a crease.
        signed = n*dot(n,norm[ids]).sign()
        mean = average(signed,side_w,ids,m*2)
        direction = unit(mean)
        noise = (1-dot(mean,mean)).clamp_min(0)
        gap = 1-dot(direction[::2],direction[1::2]).square()
        wedge &= (gap>2*(noise[::2]+noise[1::2])+.04).flatten()
        wedge &= allow.flatten()
        if spectral=='hybrid':
            # Apply the ambiguity veto only in verified wedges. Near-parallel
            # patches have no unique orientation winner, but a reliable depth fit.
            fit_ok = torch.where(wedge[g,None],fit_ok,ordinary)
    edge = wedge[g,None] & fit_ok & (dist>0)
    return dict(ids=ids,g=g,center=center,norm=norm,line=line,tangent=tangent,inward=inward,
                anchor=anchor,dist=dist,height=height,ok=fit_ok,edge=edge,wedge=wedge)


def paired(x,c,w,t,spacing=.055):
    # A bin is admitted only when both sheets contain evidence. Its two sites
    # share an axial coordinate, never a normal, colour or centroid.
    g,ids = t['g'],t['ids']
    line = t['line']
    loc = dot(x,line[g])
    use = (t['edge'] & (t['dist']<.105)).flatten()
    code = g[use]*1048576+(loc[use,0]/spacing).floor().long()+524288
    keys,j = torch.unique(code,return_inverse=True)
    side = ids[use]%2
    group = j*2+side
    m = len(keys)
    mass = total(w[use],group,2*m)
    keep = (mass.view(-1,2)>.55).all(1)
    block = keys[keep]//1048576
    s = ((keys[keep]%1048576-524288).float()+.5)*spacing
    left = t['anchor'][block]
    mid = left+line[block]*(s[:,None]-dot(left,line[block]))
    ii = (block[:,None]*2+x.new_tensor([0,1],dtype=torch.long)).flatten()
    color = average(c[use],w[use],group,2*m)[keep.repeat_interleave(2)]
    pos = mid.repeat_interleave(2,0)+.55*spacing*t['inward'][ii]
    return pos,color,ii,group,keep,use


def quat(basis):
    q = Rotation.from_matrix(basis.cpu().numpy()).as_quat()[:,[3,0,1,2]]
    return torch.as_tensor(q,dtype=basis.dtype,device=basis.device)


def frame(n):
    least = F.one_hot(n.abs().argmin(1),3).float()
    v = unit(torch.linalg.cross(n,least))
    return v,unit(torch.linalg.cross(n,v))


def compress(obs,budget,mode,guard=None):
    x,n,c,w,z = obs
    edge_mode = mode in ('paired','spectral','checked','hinge','linked','verified')
    enabled = mode != 'voxel'
    info = dict(samples=len(x))
    if enabled:
        version = ('hybrid' if mode in ('hinge','flat','linked','verified') else
                   'check' if mode=='checked' else mode=='spectral')
        t = charts(x,n,w,spectral=version)
        i = t['ids']
        ok = t['ok']
        axis = t['norm'][i]
        x = torch.where(ok,x-t['height']*axis,x)
        n = torch.where(ok,axis,n)
        flag = torch.where(ok[:,0],i+1,0)
        # Distinguish confidently fitted sheets and abstain from ambiguous samples.
        rem = torch.ones(len(x),dtype=torch.bool,device=x.device)
        if edge_mode:
            px,pc,pi,groups,keep,use = paired(x,c,w,t)
            if guard is not None and len(px):
                from guard import priority_factor
                pairs = (priority_factor(px,guard)>0).reshape(-1,2).all(1)
                keep[keep.clone()] = pairs
                px,pc,pi = (v[pairs.repeat_interleave(2)] for v in (px,pc,pi))
            rem[use] &= ~(keep[groups//2] & (t['dist'][use,0]<.050))
            rem &= ~(t['wedge'][t['g']] & (~ok.flatten() | (t['dist'][:,0]<=0)))
            if mode in ('linked','verified') and len(px):
                from lattice import connect
                px,pc,pi = connect(x,n,c,w,t,px,pc,pi,verified=mode=='verified')
                if guard is not None and len(px):
                    accepted = (priority_factor(px,guard)>0).reshape(-1,2).all(1)
                    px,pc,pi = (v[accepted.repeat_interleave(2)] for v in (px,pc,pi))
            if len(px)>budget//3:
                sel = torch.randperm(len(px)//2,device=x.device)[:budget//6]
                sel = (2*sel[:,None]+torch.arange(2,device=x.device)).flatten()
                px,pc,pi = px[sel],pc[sel],pi[sel]
        info.update(planes=int(ok.sum()),wedges=int(t['wedge'].sum()))
        x,c,w,n,z,flag = (a[rem] for a in (x,c,w,n,z,flag))
    else:
        flag = torch.zeros(len(x),device=x.device,dtype=torch.long)
    if not edge_mode:
        px,pc = x[:0],c[:0]
    count = budget-len(px)
    # Signed 3D lattice key with a local split for each resolved plane.
    cell = voxel(x,.045)
    code = cell*4+torch.where(flag>0,1+(flag-1)%2,0)
    if enabled:
        # Avoid combining the same parity of IDs on opposite sides of a block boundary.
        code = code*8+((x/.54).floor().long().remainder(2)*x.new_tensor([1,2,4],dtype=torch.long)).sum(1)
    keys,g = torch.unique(code,return_inverse=True)
    m = len(keys)
    mass = total(w,g,m)
    colors = average(c,w,g,m)
    centers = average(x,w,g,m)
    contrast = (average(c.square(),w,g,m)-colors.square()).clamp_min(0).mean(1).sqrt()
    priority = mass[:,0].clamp_max(250).pow(.92)*(1+3*contrast)
    if enabled:
        priority *= 1+.45*(total((flag>0).float(),g,m)>0)
    if guard is not None:
        from guard import priority_factor
        if guard.get('soft'):
            priority = priority.pow(.83)
        priority *= priority_factor(centers,guard)
        assert int((priority>0).sum())>=count
    # Weighted sampling without replacement at exactly the requested cardinality.
    draw = torch.empty_like(priority).exponential_()
    chosen = (priority/draw).topk(count,sorted=False).indices
    best = mass.new_zeros(m).scatter_reduce_(0,g,w[:,0],'amax')
    row = torch.arange(len(g),device=g.device)
    leader = g.new_full((m,),len(g)).scatter_reduce_(0,g,torch.where(w[:,0]==best[g],row,len(g)),'amin')[chosen]
    xyz = torch.cat([centers[chosen],px])
    rgb = torch.cat([colors[chosen],pc])
    # Assign a neighbourhood area to each site.
    array = xyz.cpu().numpy()
    kd = cKDTree(array)
    d,_ = kd.query(array,k=5,workers=4)
    scale = xyz.new_tensor(d[:,1:4].mean(1)).clamp(.016,.82)[:,None]
    scale = (.77*scale).expand(-1,3).clone()
    fixed = torch.zeros(budget,dtype=torch.bool,device=x.device)
    locked = torch.zeros_like(fixed)
    if enabled:
        sheet = flag[leader]-1
        fixed[:count] = sheet>=0
        normal = n[leader]
        u,v = frame(normal)
        if edge_mode:
            all_id = torch.cat([sheet,pi])
            fixed[count:] = True
            normal = torch.cat([normal,t['norm'][pi]])
            u = torch.cat([u,t['tangent'][pi]])
            v = torch.cat([v,t['inward'][pi]])
            locked = fixed & t['wedge'][all_id//2]
            u[locked] = t['tangent'][all_id[locked]]
            v[locked] = t['inward'][all_id[locked]]
            offset = dot(xyz[locked]-t['anchor'][all_id[locked]//2],v[locked])
            scale[count:,:2] = scale.new_tensor([.033,.012])
            scale[locked,1:2] = torch.minimum(scale[locked,1:2],offset.clamp_min(.002)/2.6)
            if mode in ('linked','verified'):
                scale[locked,1:2] = torch.minimum(scale[locked,1:2],offset.clamp_min(.001)/3.65)
        scale[fixed,2] = .09*scale[fixed,:2].amin(1)
        scale[~fixed,2] *= .65
        # Convert the orthonormal frame to a proper rotation, without changing its support.
        normal = torch.linalg.cross(u,v)
        q = quat(torch.stack([u,v,normal],2))
    else:
        q = x.new_zeros((budget,4))
        q[:,0] = 1
    assert len(xyz)==budget and torch.isfinite(xyz).all()
    info.update(sites=m,paired=len(px),fixed=int(fixed.sum()),locked=int(locked.sum()))
    return dict(xyz=xyz,quat=q,scale=scale,opacity=scale.new_full((budget,),.68),
                rgb=rgb,fixed=fixed,locked=locked),info
