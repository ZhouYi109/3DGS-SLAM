"""Price both admission and eviction with the same training-view objective."""
import torch

from cover import multiscale,nearest
from trial import log_moments


def query(batch,model,d,obs,objective):
    gt = obs[batch]
    image,alpha = log_moments(model,d['views'][batch],d['k'][None],gt.shape[2],gt.shape[1])
    return objective(image,alpha,gt)


def costs(model,proposed,d,obs,objective,views,retention,pricing):
    # Probe the derivative of each opacity, with colours and geometry detached.
    # Rasterization ignores opacity below 1/255. Use a small finite probe.
    k = len(model['xyz'])
    merged = {key:torch.cat([v,proposed[key]]) for key,v in model.items()}
    merged['opacity'][:k] *= retention
    op = merged['opacity'].requires_grad_()
    price = torch.zeros_like(op[:k])
    gain = torch.zeros_like(op[k:])
    if pricing=='mass':
        # The red-channel Jacobian sums front-to-back compositing weights.
        rgb = merged['rgb'].requires_grad_()
    with torch.enable_grad():
        for batch in views.split(6):
            gt = obs[batch]
            image,alpha = log_moments(merged,d['views'][batch],d['k'][None],gt.shape[2],gt.shape[1])
            loss = objective(image,alpha,gt)
            slope = -torch.autograd.grad(loss,op,retain_graph=pricing=='mass')[0]*len(batch)
            if pricing=='mass':
                response = torch.autograd.grad(image[...,0].mean(),rgb)[0][:k,0]
                # Upper bound on mean absolute RGB change under frozen sorting,
                # ignoring renderer truncation. The finite check uses the full loss.
                price.add_(response*(1.16*len(batch)))
            else:
                price.add_(slope[:k].relu()*model['opacity'])
            gain.add_(slope[k:])
    return price/len(views),gain*op[k:].detach()/len(views)


def check(model,d,obs,objective,views):
    return sum(query(b,model,d,obs,objective)*len(b) for b in views.split(8))/len(views)


def probes(points,epsilon):
    # Subsample only the training point cloud, independently of active sites.
    rng = torch.Generator(device=points.device).manual_seed(162)
    picks = torch.randperm(len(points),device=points.device,generator=rng)[:180000]
    p = dict(xyz=points[picks],quat=points.new_zeros((len(picks),4)))
    multiscale(p,points,epsilon)
    valid = p['anchored'][:,0]
    return p['xyz'][valid],p['reference'][1][valid],epsilon


def affinity(model,samples,j=None,footprint=False):
    # Joint evidence of proximity and alignment to each fixed training plane.
    x,n,eps = samples
    if j is None:
        _,j = nearest(x,model['xyz'],8)
    delta = model['xyz'][j]-x[:,None]
    q = model['quat'][j]
    v = -q[:,:,1:]
    t = 2*torch.linalg.cross(v,n[:,None])
    normal = n[:,None]+q[:,:,:1]*t+torch.linalg.cross(v,t)
    offset = (delta*n[:,None]).sum(2).abs()
    extent = offset+3*(model['scale'][j]*normal).norm(dim=2)
    if footprint:
        # Orthographic peak along the probe normal. Whiten both the offset
        # and ray, then project onto the ray before computing the residual.
        t = 2*torch.linalg.cross(v,delta)
        local = delta+q[:,:,:1]*t+torch.linalg.cross(v,t)
        inv = 1/model['scale'][j].clamp_min(1e-7)
        ray = torch.nn.functional.normalize(normal*inv,dim=2)
        position = local*inv
        perp = position-ray*(position*ray).sum(2,keepdim=True)
        distance = perp.square().sum(2)
        visible = model['opacity'][j]
    else:
        visible = (model['opacity'][j]/.1).clamp_max(1)
        distance = delta.square().sum(2)/(4*eps)**2
    w = visible*torch.exp(-.5*(distance+(extent/eps).square()))
    return w,j


@torch.no_grad()
def refresh(bank,live):
    if 'samples' not in bank:
        bank['samples'] = probes(bank['points'],bank['epsilon'])
    x = bank['samples'][0]
    bank['neighbors'] = nearest(x,live['xyz'],8)[1]


def coverage_loss(bank,live):
    # Re-use the same metric between exchanges, with a fixed local candidate list.
    x,n,eps = bank['samples']
    idx = torch.randint(len(x),(4096,),device=x.device)
    score,_ = affinity(live,(x[idx],n[idx],eps),bank['neighbors'][idx],bank['footprint'])
    return 1-score.amax(1).mean()


def coverage_prices(live,proposal,samples,footprint):
    # For a maximum-coverage objective each witness has a unique marginal
    # removal loss (best minus runner-up) and a possible insertion gain.
    w,j = affinity(live,samples,footprint=footprint)
    best,rank = w.topk(2,dim=1)
    current = best[:,0]
    owner = j.gather(1,rank[:,:1])[:,0]
    penalty = torch.zeros_like(live['opacity']).index_add_(0,owner,current-best[:,1])
    w,j = affinity(proposal,samples,footprint=footprint)
    val,rank = w.max(1)
    winner = j.gather(1,rank[:,None])[:,0]
    reward = torch.zeros_like(proposal['opacity']).index_add_(0,winner,(val-current).relu())
    return penalty/len(w),reward/len(w),current.mean()


@torch.no_grad()
def exchange(bank,live,model,d,obs,objective,variables,optim,round_id):
    size = len(live['xyz'])
    subset = slice(round_id,None,bank['rounds'])
    proposal = {key:v[subset].contiguous() for key,v in bank['candidates'].items()}
    plane_count = multiscale(proposal,bank['points'],bank['epsilon'])
    bound = proposal.pop('anchored')
    origin,n,_ = proposal.pop('reference')
    proposal['scale'][:,2] = torch.where(bound[:,0],
        proposal['scale'][:,2].clamp_max(2*bank['epsilon']/9),proposal['scale'][:,2])
    proposal['opacity'] = live['opacity'].new_full((len(bound),),bank['probe'])
    order = torch.arange(len(obs),device=bound.device)
    score = order[round_id%2::2]
    verify = order[1-round_id%2::2]
    price,gain = costs(live,proposal,d,obs,objective,score,bank['retention'],bank['pricing'])
    lam = bank['surface']
    if lam:
        if 'samples' not in bank:
            bank['samples'] = probes(bank['points'],bank['epsilon'])
        penalty,reward,coverage = coverage_prices(live,proposal,bank['samples'],bank['footprint'])
        price += lam*penalty
        gain += lam*reward
    budget = min(len(gain),int(size*bank['fraction']))
    value,src = gain.topk(budget)
    cost,dst = price.topk(budget,largest=False)
    positive = value>cost
    src,dst = src[positive],dst[positive]
    if bank['random']:
        rng = torch.Generator(device=src.device).manual_seed(154+round_id)
        src = torch.randperm(len(gain),device=src.device,generator=rng)[:len(src)]
    before = check(live,d,obs,objective,verify)
    result = dict(plane_candidates=plane_count,candidates=len(gain),offers=len(src),
                  before=float(before),predicted_gain=float((gain[src]-price[dst]).sum()),
                  zero_cost=int((price==0).sum()),
                  accepted=0,after=float(before),attempts=[])
    if lam:
        result.update(probes=len(bank['samples'][0]),surface_before=float(coverage),
                      surface_after=float(coverage))
    # Verify finite, interacting changes on complementary training views.
    while len(src) and len(result['attempts'])<3:
        trial = {key:v.index_copy(0,dst,proposal[key][src]) for key,v in live.items()}
        after = check(trial,d,obs,objective,verify)
        result['attempts'].append([len(src),float(after)])
        improvement = before-after
        if lam:
            new_coverage = affinity(trial,bank['samples'],footprint=bank['footprint'])[0].amax(1).mean()
            improvement += lam*(new_coverage-coverage)
        if improvement>0:
            if lam:
                result.update(surface_after=float(new_coverage))
            result.update(accepted=len(src),after=float(after),
                          old_opacity=float(live['opacity'][dst].mean()),
                          new_anchored=int(bound[src].sum()),old_anchored=int(model['anchored'][dst].sum()))
            for key in ('xyz','scale','quat'):
                model[key][dst] = proposal[key][src]
            model['anchored'][dst] = bound[src]
            model['reference'][0][dst] = origin[src]
            model['reference'][1][dst] = n[src]
            reset = [0,0,proposal['rgb'][src],torch.logit(proposal['opacity'][src]),proposal['quat'][src]]
            for param,initial in zip(variables,reset,strict=True):
                param[dst] = initial
                for state in optim.state[param].values():
                    if state.shape==param.shape:
                        state[dst] = 0
            break
        src,dst = src[:len(src)//2],dst[:len(dst)//2]
    bank['history'].append(result)
    print('exchange',result,flush=True)
