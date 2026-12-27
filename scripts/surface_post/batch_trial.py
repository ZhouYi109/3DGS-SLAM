"""Measure nonlinear interactions and error-controlled stopping for E189 edits."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from bench import clock
from edit_trial import MIN_ALPHA, inputs, iter_crops, modified_pair, objective

METRICS = ('rgb', 'interval')
TOLERANCES = {'tight': (.00025, .003), 'standard': (.001, .01)}
SIZES = (2, 4, 8, 12)


def read_candidates(folder):
    params = json.loads((folder/'summary.json').read_text())
    grouped = defaultdict(list)
    with (folder/'edits.csv').open(newline='') as file:
        for row in csv.DictReader(file):
            grouped[row['frame0'], row['frame1'], int(row['crop'])].append(row)
    assert len(grouped) == params['crops']
    return grouped, params


class ReRender:
    """All operations refer to the original rows. A state contains disjoint edits."""

    def __init__(self, crops, pools, setup, rows):
        self.pools = pools
        self.setup = setup
        self.old = [objective(pool, params) for pool, params in zip(pools, setup, strict=True)]
        first_ids = crops[0][0].cpu().tolist()
        second_ids = {global_id: local for local, global_id in enumerate(crops[1][0].cpu().tolist())}
        self.edits = []
        for row in rows:
            drop, keep = int(row['drop']), int(row['keep'])
            self.edits.append(((drop, second_ids.get(first_ids[drop])),
                               (keep if keep >= 0 else None, second_ids.get(first_ids[keep]) if keep >= 0 else None),
                               modified_pair(pools[0], drop, keep)))
        self.cache = {}
        self.evaluations = [0, 0]

    def delta(self, selected, view):
        if not selected:
            return np.zeros(4)
        key = (view, tuple(sorted(selected)))
        if key not in self.cache:
            pool = self.pools[view].clone()
            for action in selected:
                removed, kept, new = self.edits[action]
                if removed[view] is not None:
                    pool[removed[view], 10] = 0
                if kept[view] is not None:
                    pool[kept[view]] = new
            now = objective(pool,self.setup[view])
            self.cache[key] = (now-self.old[view]).cpu().numpy().astype(float)
            self.evaluations[view] += 1
        return self.cache[key]


def nonconflicting(rows, order):
    """Disjoint parameter rows do not imply disjoint projected coverage."""
    selected = []
    reserved = set()
    for i in order:
        edit = rows[i]
        touched = {int(edit['drop']),int(edit['keep'])} - {-1}
        if not touched & reserved:
            selected.append(int(i))
            reserved |= touched
    return selected


def overlap(pixel, rows):
    support = []
    for row in rows:
        touched = [int(row['drop'])]
        if int(row['keep'])>=0:
            touched.append(int(row['keep']))
        support.append((pixel[:,touched]>=MIN_ALPHA).any(1))
    return torch.stack(support,dim=1)


def within(delta, tolerances):
    return bool((delta[:2] <= np.asarray(tolerances)+1e-7).all())


def additive(order, deltas, tolerances):
    accepted = []
    predicted = np.zeros(2)
    for edit in order:
        total = predicted+deltas[edit]
        if within(total,tolerances):
            accepted.append(edit)
            predicted = total
    return accepted,len(order)


def verified(order, backend, tolerances):
    accepted = []
    attempted = 0

    def try_block(block):
        nonlocal attempted
        attempted += 1
        if within(backend.delta(accepted+block,0),tolerances):
            accepted.extend(block)
        elif len(block)>1:
            mid = len(block)//2
            try_block(block[:mid])
            try_block(block[mid:])

    if order:
        try_block(order)
    return accepted,attempted


def describe_delta(row, name, delta):
    for key,value in zip(('rgb','interval','hit','front'),delta,strict=False):
        row[f'{name}_{key}'] = float(value)


def crop_experiment(backend, rows, pixel, frame, check_frame, crop):
    key = dict(frame0=frame,frame1=check_frame,crop=crop)
    linear = np.array([[float(r[k]) for k in METRICS] for r in rows])
    single = [np.array([[float(r[f'{s}_{k}']) for k in ('rgb','interval','hit','front')]
                        for r in rows]) for s in ('fit','check')]
    # Compare recorded single candidates against independent renders in this run.
    i = crop % len(rows)
    for view in (0,1):
        np.testing.assert_allclose(backend.delta([i],view),single[view][i],atol=4e-6,rtol=.002)

    candidates = len(rows)
    ordering = np.maximum(rankdata(linear[:,0]),rankdata(linear[:,1]))
    orders = {'joint': nonconflicting(rows,np.argsort(ordering,kind='stable')),
              'visible': nonconflicting(rows,np.argsort([float(r['visible']) for r in rows],kind='stable'))}
    footprints = overlap(pixel,rows)
    prefixes,stops = [],[]
    for order_name,order in orders.items():
        for n in SIZES:
            if len(order)<n:
                continue
            edits = order[:n]
            count = footprints[:,edits].sum(dim=1)
            shared = float((count>=2).sum()/((count>=1).sum().clamp_min(1)))
            pair = dict(**key,order=order_name,count=n,overlap=shared)
            describe_delta(pair,'linear',linear[edits].sum(0))
            for v,view in enumerate(('fit','check')):
                describe_delta(pair,'sum_'+view,single[v][edits].sum(0))
                describe_delta(pair,'true_'+view,backend.delta(edits,v))
            prefixes.append(pair)
        for profile,tol in TOLERANCES.items():
            methods = {'linear':lambda: additive(order,linear,tol),
                       'sum':lambda: additive(order,single[0][:,:2],tol),
                       'verify':lambda: verified(order,backend,tol)}
            for method,choose in methods.items():
                accepted,attempts = choose()
                vals = [backend.delta(accepted,v) for v in (0,1)]
                row = dict(**key,order=order_name,rule=method,tol=profile,
                           pool=candidates,available=len(order),accepted=len(accepted),
                           merges=sum(rows[j]['edit']=='merge' for j in accepted),
                           attempts=attempts,passes_fit=int(within(vals[0],tol)),
                           passes_check=int(within(vals[1],tol)))
                if method=='verify':
                    assert row['passes_fit']
                for v,view in enumerate(('fit','check')):
                    describe_delta(row,view,vals[v])
                stops.append(row)
    return prefixes,stops


def interaction_summary(rows):
    records = []
    for order in ('joint','visible'):
        for count in SIZES:
            r = [x for x in rows if x['order']==order and x['count']==count]
            if not r:
                continue
            entry = dict(order=order,count=count,n=len(r),
                         median_overlap=float(np.median([x['overlap'] for x in r])))
            for view in ('fit','check'):
                for metric in METRICS:
                    actual = np.array([x[f'true_{view}_{metric}'] for x in r])
                    linear = np.array([x[f'sum_{view}_{metric}'] for x in r])
                    err = np.abs(actual-linear)
                    entry[f'{view}_{metric}_median_abs_interaction'] = float(np.median(err))
                    entry[f'{view}_{metric}_p90_abs_interaction'] = float(np.quantile(err,.9))
            for profile,tol in TOLERANCES.items():
                for view in ('fit','check'):
                    actual = [within([x[f'true_{view}_{k}'] for k in METRICS],tol) for x in r]
                    predicted = [within([x[f'sum_{view}_{k}'] for k in METRICS],tol) for x in r]
                    entry[f'{profile}_{view}_false_safe'] = sum(p and not a for p,a in zip(predicted,actual))
                    entry[f'{profile}_{view}_false_reject'] = sum(a and not p for p,a in zip(predicted,actual))
            records.append(entry)
    return records


def stopping_summary(rows):
    records = []
    for profile in TOLERANCES:
        for order in ('joint','visible'):
            for method in ('linear','sum','verify'):
                r = [x for x in rows if x['tol']==profile and x['order']==order and x['rule']==method]
                counts = np.array([x['accepted'] for x in r])
                active = [x for x in r if x['accepted']]
                records.append(dict(tol=profile,order=order,rule=method,n=len(r),active=len(active),
                    edits=int(counts.sum()),available=sum(x['available'] for x in r),
                    merges=sum(x['merges'] for x in r),
                    count_p10_50_90=np.quantile(counts,[.1,.5,.9]).tolist(),
                    fit_fail=sum(not x['passes_fit'] for x in r),
                    check_fail=sum(not x['passes_check'] for x in r),
                    mean_fit_checks=float(np.mean([x['attempts'] for x in r])) if method=='verify' else 0.,
                    check_rgb_mean=float(np.mean([x['check_rgb'] for x in r])),
                    check_interval_mean=float(np.mean([x['check_interval'] for x in r])),
                    check_hit_mean=float(np.mean([x['check_hit'] for x in r]))))
    return records


def save_rows(out, name, rows):
    with (out/name).open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main(src,dst,limit):
    t = clock()
    archive,params = read_candidates(src)
    dst.mkdir(parents=True,exist_ok=True)
    if (dst/'summary.json').exists():
        raise FileExistsError(dst)
    world,d,hits,chosen,key_count = inputs(params['pairs'])
    setup_s = clock()-t
    rng = np.random.default_rng(188)
    prefixes,stops,restored = [],[],set()
    rerender_s = 0.
    counts = np.zeros(2,dtype=np.int64)
    for first in chosen:
        second = int(first)+1
        a,b = d['names'][first],d['names'][second]
        for i,pair,crops,p,q,choices,pixel,_ in iter_crops(
                world,d,hits,int(first),second,4,rng):
            rows = archive[(a,b,i)]
            assert choices == [(int(r['drop']),int(r['keep']),r['edit'],int(r['region'])) for r in rows]
            restored.add((a,b,i))
            begin = clock()
            backend = ReRender(crops,(p,q),pair,rows)
            pre,stop = crop_experiment(backend,rows,pixel,a,b,i)
            rerender_s += clock()-begin
            counts += backend.evaluations
            prefixes.extend(pre)
            stops.extend(stop)
            if limit and len(restored)>=limit:
                break
        if limit and len(restored)>=limit:
            break
        print(first,len(restored),flush=True)
    if not limit:
        assert restored==archive.keys()
    assert prefixes and stops
    save_rows(dst,'prefixes.csv',prefixes)
    save_rows(dst,'stops.csv',stops)
    result = dict(crops=len(restored),candidate_rows=sum(len(archive[k]) for k in restored),
                  view_pairs=len({(k[0],k[1]) for k in restored}),training_keys_loaded=key_count,
                  prefixes=len(prefixes),stops=len(stops),setup_s=setup_s,
                  replay_and_verify_s=rerender_s,rerender_by_view=counts.tolist(),
                  fit_tolerances=TOLERANCES,interaction=interaction_summary(prefixes),
                  stopping=stopping_summary(stops),wall_s=clock()-t)
    (dst/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for row in result['stopping']:
        print(row,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('dst',type=Path)
    p.add_argument('--limit',type=int,default=0)
    main(**vars(p.parse_args()))
