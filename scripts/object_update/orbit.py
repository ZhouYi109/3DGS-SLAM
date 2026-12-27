"""E076. Does transport agreement exceed accidental agreement on the support orbit?"""
import csv
import json
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def estimate_plane(xyz, plane, center):
    # Local robust fit seeded only by the dataset support plane.
    n = plane[:3].copy()
    b = plane[3]
    pool = xyz[(np.linalg.norm(xyz[:, :2]-center[:2],axis=1)<.25)]
    for radius in (.045,.025,.015,.009):
        fit = pool[np.abs(pool@n+b)<radius]
        if len(fit)<100:
            break
        m = np.median(fit,0)
        v = np.linalg.eigh((fit-m).T@(fit-m))[1][:,0]
        if abs(v@n)<.96:
            break
        n = v*np.sign(v@n)
        b = -np.median(fit@n)
    return np.r_[n,b]


def geometry(p):
    xyz = p['xyz'].astype(float)
    center = (p['lo']+p['hi'])/2
    pl = estimate_plane(xyz,p['plane'],center)
    h = xyz@pl[:3]+pl[3]
    return xyz, pl, h


def offsets(n):
    t = np.cross(n,[1,0,0])
    t /= np.linalg.norm(t)
    u = np.cross(n,t)
    ang = np.arange(8)*np.pi/4
    v = np.cos(ang)[:,None]*t+np.sin(ang)[:,None]*u
    return np.vstack([v*.045,v*.095])


def response(query, rgb, target, colors, n):
    # Distances to 16 support-preserving pseudo-motions, compared with actual motion.
    tree = cKDTree(target)
    disp = offsets(n)
    Q = np.concatenate([query[None], query[None]+disp[:,None]],axis=0)
    d,j = tree.query(Q, distance_upper_bound=.065)
    col = np.linalg.norm(colors[np.minimum(j,len(colors)-1)]-rgb,axis=2)
    geo = np.exp(-.5*(d/.018)**2)
    joint = geo*np.exp(-.5*(col/65)**2)
    def contrast(val):
        return [val[0], val[0]-val[1:9].mean(0), val[0]-val[9:].mean(0)]
    return np.array(contrast(geo)+contrast(joint)).T


def pair(old,new,rng,noise):
    x, source, height = geometry(old)
    y, dest, _ = geometry(new)
    lo,hi = old['lo'],old['hi']
    box = ((x >= lo-[.025,.025,.05]) & (x <= hi+[.025,.025,.025])).all(1) & (height>=-.03)
    index = np.flatnonzero(box)
    if len(index)>2400:
        index = rng.choice(index,2400,replace=False)
    point = x[index]
    h = height[index]
    raw = point@old['plane'][:3]+old['plane'][3]
    normals = np.nan_to_num(old['normal'][index])
    angle = np.abs(normals@source[:3]).clip(0,1)
    rgb = old['rgb'].astype(float)
    T = new['T']@np.linalg.inv(old['T'])
    moved = point@T[:3,:3].T+T[:3,3]
    if noise:
        pivot = new['T'][:3,3]
        moved = Rotation.from_rotvec(rng.normal(0,.06,3)).apply(moved-pivot)+pivot+rng.normal(0,.012,3)
    v = response(moved,rgb[index],y,new['rgb'].astype(float),dest[:3])
    self_v = response(point,rgb[index],x,rgb,source[:3])
    geom = np.stack([raw.clip(-.03,.06), h.clip(-.03,.06),np.abs(h).clip(0,.04),angle],1)
    return np.column_stack([geom,v,self_v]), old['gt'][index], np.abs(h)<=.025, index


def dataset(folder,noise,phase):
    rows = json.loads((folder/'index.json').read_text())
    for a,b in combinations(rows,2):
        if a['room']!=b['room'] or a['visit']>=b['visit'] or a['obj']!=b['obj']:
            continue
        if (a['room']=='Office') != (phase=='dev'):
            continue
        if np.linalg.norm(np.subtract(a['center'],b['center'])) < .12:
            continue
        rng = np.random.default_rng(849+rows.index(a)*1000+rows.index(b))
        with np.load(folder/a['file']) as old, np.load(folder/b['file']) as new:
            X,y,belt,index = pair(old,new,rng,noise)
        yield a['file'],b['file'],X,y,belt,index


def metrics(y, p):
    tp=int((p&y).sum())
    fp=int((p&~y).sum())
    fn=int((~p&y).sum())
    return dict(tp=tp,fp=fp,fn=fn,neg=int((~y).sum()),n=len(y),
                iou=tp/max(1,tp+fp+fn),f1=2*tp/max(1,2*tp+fp+fn),damage=fp/max(1,int((~y).sum())))


def evaluate(folder, out, noise):
    d=list(dataset(folder,noise,'dev'))
    dev=np.concatenate([r[2] for r in d])
    gt=np.concatenate([r[3] for r in d])
    methods={'geometry':[0,1,2,3], 'match':[0,1,2,3,4,7],
             'self':[0,1,2,3,11,12,14,15], 'orbit':list(range(10)),
             'both':list(range(10))+[11,12,14,15]}
    models={}
    for name,ix in methods.items():
        sc=StandardScaler().fit(dev[:,ix])
        model=LogisticRegression(C=.1,max_iter=300).fit(sc.transform(dev[:,ix]),gt)
        models[name]=sc,model
    thr=max(np.arange(0,.041,.001),key=lambda v:metrics(gt,dev[:,1]>v)['iou'])
    print('development',len(d),'plane threshold',thr,flush=True)
    records=[]
    for i,(a,b,X,y,belt,index) in enumerate(dataset(folder,noise,'test')):
        results={'plane':X[:,1]>thr}
        for name,ix in methods.items():
            sc,model=models[name]
            results[name]=model.predict(sc.transform(X[:,ix])).astype(bool)
        for name,pred in results.items():
            for label,m in [('all',np.ones(len(y),bool)),('contact',belt)]:
                records.append(dict(old=a,new=b,method=name,area=label,**metrics(y[m],pred[m])))
        if not noise:
            np.savez_compressed(out/f'pair{i:03}.npz',index=index,y=y,belt=belt,**results)
    with (out/('noisy.csv' if noise else 'paired.csv')).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    for area in ('all','contact'):
        for method in ('plane',*methods):
            r=[s for s in records if s['area']==area and s['method']==method]
            tp,fp,fn,neg=[sum(s[k] for s in r) for k in ('tp','fp','fn','neg')]
            print(area,method,len(r),'IoU,macroIoU,damage', np.round(
                [tp/(tp+fp+fn),np.mean([s['iou'] for s in r if s['tp']+s['fn']]),fp/neg],4))


if __name__=='__main__':
    start=perf_counter()
    dest=Path('runs/E076')
    dest.mkdir(exist_ok=True,parents=True)
    for noise in (False,True):
        evaluate(Path('objects'),dest,noise)
    print('seconds',perf_counter()-start)
