"""Register neighbouring line fragments, then resample a witnessed pair lattice."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch


def connect(x,n,c,w,t,y,colors,idx,h=.055,verified=False):
    if len(idx)==0:
        return y,colors,idx
    # Build a sparse graph over axial samples, not over all input Gaussians.
    def cpu(v):
        return v.detach().cpu().numpy().astype(np.float64)
    ii = idx.reshape(-1,2)
    origin = cpu(y[::2]-.55*h*t['inward'][ii[:,0]])
    axis = cpu(t['tangent'][ii[:,0]])
    across = cpu(t['inward'][ii])
    count = len(axis)
    a,b = cKDTree(origin).query_pairs(.36,output_type='ndarray').T
    delta = origin[a]-origin[b]
    valid = (np.abs((axis[a]*axis[b]).sum(1))>.993)
    for j in (a,b):
        valid &= np.linalg.norm(np.cross(delta,axis[j]),axis=1)<.012
    same = (across[a]*across[b]).sum(2).min(1)
    flip = (across[a]*across[b,::-1]).sum(2).min(1)
    valid &= np.maximum(same,flip)>.96
    graph = coo_matrix((np.ones(valid.sum()),(a[valid],b[valid])),shape=(count,count))
    size,label = connected_components(graph,directed=False)
    anchors = np.unique(label,return_index=True)[1]
    aligned = axis*np.sign((axis*axis[anchors[label]]).sum(1,keepdims=True))
    mass = np.bincount(label)[:,None]
    def mean(v):
        out = np.zeros((size,3))
        np.add.at(out,label,v)
        return out/mass
    center,direction = mean(origin),mean(aligned)
    direction /= np.linalg.norm(direction,axis=1,keepdims=True).clip(1e-7)
    pos = ((origin-center[label])*direction[label]).sum(1)
    # Reject chain drift. Global agreement must also hold, not just pairwise agreement.
    residual = np.linalg.norm(origin-center[label]-pos[:,None]*direction[label],axis=1)
    err = np.zeros(size)
    np.maximum.at(err,label,residual)
    raw = err[label]>.010
    loc = np.rint(pos/h).astype(int)
    # At most four extra sites on each end. Every requested site, including
    # sites in gaps, must have matching observations on both sides.
    candidates = np.stack([np.repeat(label,9),np.repeat(loc,9)+np.tile(np.arange(-4,5),count)],1)
    comp,slot = np.unique(candidates,axis=0).T
    ok = err[comp]<=.010
    comp,slot = comp[ok],slot[ok]
    query = center[comp]+(slot*h)[:,None]*direction[comp]
    nearest = cKDTree(np.stack([label*20.,pos],1)).query(np.stack([comp*20.,slot*h],1))[1]
    indices = ii[torch.as_tensor(nearest,device=x.device)]
    pred = x.new_tensor(query)[:,None,:]+.55*h*t['inward'][indices]
    # Use a local radius graph with two independent normal and residual tests.
    # A missing side drops the entire pair. No averaging across the hinge.
    p = pred.flatten(0,1)
    tree = cKDTree(x.cpu().numpy())
    dist,j = tree.query(p.cpu().numpy(),k=48,workers=4)
    j = torch.as_tensor(j,device=x.device)
    d = x[j]-p[:,None]
    norm = t['norm'][indices.flatten()][:,None]
    v = t['inward'][indices.flatten()][:,None]
    valid = ((n[j]*norm).sum(2).abs()>.93)&((d*norm).sum(2).abs()<.015)
    valid &= ((d*v).sum(2)>-.027)&(x.new_tensor(dist)<.045)
    if verified:
        opposite = norm.view(-1,2,1,3).flip(1).reshape(-1,1,3)
        valid &= (n[j]*norm).sum(2).abs()>(n[j]*opposite).sum(2).abs()+.04
    coeff = w[j,0]*valid/(1+(x.new_tensor(dist)/.02).square())
    denom = coeff.sum(1,keepdim=True)
    rgb = (coeff[:,:,None]*c[j]).sum(1)/denom.clamp_min(1e-7)
    use = ((valid.sum(1)>=2)&(denom[:,0]>.4)).view(-1,2).all(1).repeat_interleave(2)
    if verified:
        # Fit two local offsets using *disjoint* witnesses and a shared correction
        # in the plane perpendicular to the crease. Reject extrapolation when
        # the inferred crease moves more than half of the nominal side margin.
        residual = (d*norm).sum(2)
        off = ((coeff*residual).sum(1,keepdim=True)/denom.clamp_min(1e-7))
        a,b = norm[::2,0],norm[1::2,0]
        cos = (a*b).sum(1,keepdim=True)
        r,s = off[::2],off[1::2]
        correction = ((r-s*cos)*a+(s-r*cos)*b)/(1-cos.square()).clamp_min(.05)
        correction = correction.repeat_interleave(2,0)
        use &= correction.norm(dim=1)<.008
        p = p+.35*correction
    old = torch.as_tensor(raw,device=x.device).repeat_interleave(2)
    return (torch.cat([p[use],y[old]]), torch.cat([rgb[use],colors[old]]),
            torch.cat([indices.flatten()[use],idx[old]]))


def verify_pair(x,n,c,w,t,y,colors,idx):
    return connect(x,n,c,w,t,y,colors,idx,verified=True)
