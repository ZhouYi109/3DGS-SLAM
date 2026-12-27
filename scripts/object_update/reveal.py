"""E079. Independent ObChange support-retention probe (metric point clouds)."""
import csv
import json
import sys
import zipfile
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from orbit import estimate_plane


def rays(x, object_id, direction):
    # Isotropic splats in a 6 mm orthographic grid with a 3x3 footprint.
    n = np.array(direction, float)
    n /= np.linalg.norm(n)
    u = np.cross(n, [0,1,0])
    u /= np.linalg.norm(u)
    v = np.cross(n,u)
    xy = x @ np.stack([u,v]).T/.006
    z = -x@n
    ij = np.rint(xy).astype(int)
    delta = np.array([(a,b) for a in [-1,0,1] for b in [-1,0,1]])
    pixel = ij[:,None,:]+delta
    code = (pixel[:,:,0]*65536+pixel[:,:,1]).ravel()
    a = (.7*np.exp(-.5*((pixel-xy[:,None])**2).sum(2))).ravel()
    index = np.arange(len(code))//9
    order = np.lexsort((z[index],code))
    i, r, a = index[order], code[order], a[order]
    first = np.maximum.accumulate(np.where(r!=np.roll(r,1),np.arange(len(i)),0))
    def trans(flag):
        s = np.r_[0,np.cumsum(np.log1p(-a)*flag)[:-1]]
        return np.exp(s-s[first])
    own = np.where(object_id[i],trans(object_id[i]),trans(~object_id[i]))
    base, full = own*a, trans(1)*a
    # Only the designated source object can leave; its own response is excluded.
    def reduce(w):
        return np.bincount(i,weights=w,minlength=len(x))
    return np.stack([reduce(base**2),reduce((base-full)**2*(~object_id[i])),reduce(full**2)])


def budgets(upper,response,ratio):
    n=int(len(upper)*ratio)
    first=np.argsort(-upper,kind='stable')
    cap=upper[first[n:]].sum()*1.10
    lo,hi=0.,1.
    best=first[:n]
    for j in range(36):
        mult=(lo+hi)/2
        idx=np.argpartition(-(upper*mult+response*(1-mult)),n)[:n]
        if upper.sum()-upper[idx].sum()<=cap:
            hi=mult
            best=idx
        else:
            lo=mult
    return {'isolated':first[:n],'exact':best}


def future_planes(z,folder):
    # Only ground-truth object indices in the later cloud are excluded from evaluation.
    for name in sorted(n for n in z.namelist() if n.startswith(folder+'/planes/') and n.endswith('.pcd')):
        raw=z.read(name)
        if b'DATA binary\n' not in raw:
            continue
        h,b=raw.split(b'DATA binary\n',1)
        count=int(h.split(b'POINTS ')[1].split()[0])
        if len(b)<count*32 or b'SIZE 4 4 4 4 4 4 4 4' not in h:
            continue
        y=np.frombuffer(b,'<f4',count=count*8).reshape(-1,8)[:,:3]
        ok=np.isfinite(y).all(1)
        ann=name.replace('.pcd','_GT.anno')
        if ann in z.namelist():
            for line in z.read(ann).decode().splitlines():
                # A LivingArea boolean precedes the last two point indices.
                ids=np.array([v for v in line.split()[1:] if v.isdigit()],int)
                ok[ids]=False
        yield y[ok].copy()


def compare(item,planes,ratio):
    with np.load(Path('objects')/item['file']) as s:
        xyz=s['xyz'].astype(float)
        labels=s['gt']
        mid=(s['hi']+s['lo'])/2
        plane=estimate_plane(xyz,s['plane'],mid)
    extent=np.max(np.abs(xyz[labels,:2]-mid[:2]),axis=0)+.10
    within=(np.abs(xyz[:,:2]-mid[:2])<=extent).all(1)
    old_surface=(np.abs(xyz@plane[:3]+plane[3])<=.012)&~labels&within
    valid=old_surface|labels
    x=xyz[valid]
    obj=labels[valid]
    if (~obj).sum()<100:
        return [],'old_coverage'
    # Lock the decision before reading any later observations.
    views=[[0,0,1],[1,0,1],[-1,0,1],[0,1,1],[0,-1,1]]
    u,d,s=sum(rays(x,obj,v) for v in views)
    masks=budgets(u,d,ratio)
    # Control for the number of slots dedicated to object and background.
    fixed=masks['isolated']
    subject=fixed[obj[fixed]]
    context=np.flatnonzero(~obj)
    k=len(fixed)-len(subject)
    if 0 < k < len(context):
        sub=budgets(u[context],d[context],(k+.01)/len(context))
        masks['quota']=np.r_[subject,context[sub['exact']]]
    else:
        masks['quota']=fixed
    masks.update(static=np.argsort(-s)[:int(len(x)*ratio)],full=np.arange(len(x)))
    candidates=[]
    for y in planes:
        near=y[(np.abs(y[:,:2]-mid[:2])<=extent).all(1)]
        if len(near)<100:
            continue
        h=near@plane[:3]+plane[3]
        delta=np.arange(-.06,.061,.002)
        hist=np.histogram(h,bins=delta)[0]
        j=np.convolve(hist,np.ones(6),'same').argmax()
        # Correct only normal offset between reconstructions for measurement.
        dh=delta[j]
        keep=np.abs(h-dh)<.012
        if keep.sum()>=100:
            candidates.append(near[keep]-plane[:3]*dh)
    if not candidates:
        return [],'new_coverage'
    y=max(candidates,key=len)
    under=cKDTree(x[obj,:2]).query(y[:,:2])[0]<=.009
    if under.sum()<30:
        return [],'unseen_footprint'
    rows=[]
    for key,ix in masks.items():
        bg=x[ix[~obj[ix]]]
        target=x[ix[obj[ix]]]
        near=cKDTree(bg).query(y)[0]
        self_d=cKDTree(target).query(x[obj])[0]
        rows.append(dict(method=key,before=len(x),after=len(ix),new=len(y),under=int(under.sum()),
            object_recall=float((self_d<=.01).mean()),reveal=float((near[under]<=.01).mean()),
            outside=float((near[~under]<=.01).mean()),reveal_6=float((near[under]<=.006).mean()),
            reveal_15=float((near[under]<=.015).mean())))
    return rows,'ok'


def main(out):
    start=perf_counter()
    out.mkdir(exist_ok=True,parents=True)
    z=zipfile.ZipFile('ObChange.zip')
    items=json.loads(Path('objects/index.json').read_text())
    work={}
    for a in items:
        later=[b for b in items if a['room']==b['room'] and b['visit']>a['visit']
               and b['obj']==a['obj'] and np.linalg.norm(np.subtract(a['center'],b['center']))>.12]
        if later:
            b=min(later,key=lambda r:r['visit'])
            folder=b['room']+'/scene'+str(b['visit'])
            work.setdefault(folder,[]).append(a)
    audit={}
    results=[]
    for folder, old in work.items():
        planes=list(future_planes(z,folder))
        for a in old:
            rows,status=compare(a,planes,.5)
            audit[a['file']]=status
            results.extend(dict(old=a['file'],later=folder,room=a['room'],**r) for r in rows)
        print(folder,len(results)//5,flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    report=dict(seconds=perf_counter()-start,audit=audit)
    for m in ('full','static','isolated','exact','quota'):
        report[m]={k:float(np.mean([r[k] for r in results if r['method']==m]))
                   for k in ('reveal','outside','object_recall','reveal_6','reveal_15')}
        print(m,report[m])
    (out/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main(Path('runs/E082'))
