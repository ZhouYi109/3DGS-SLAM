"""Audit edit rankings by camera pair, including the entire candidate pool."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata, spearmanr

ESTIMATES = ('footprint','visible','spread','interval','rgb')
THRESHOLD = 1e-5


def read(folder):
    with (folder/'edits.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    info = json.loads((folder/'summary.json').read_text())
    assert len(rows)==info['rows']
    patch_ids = {(r['frame0'],r['frame1'],r['crop']) for r in rows}
    keys = {(r['frame0'],r['frame1'],r['crop'],r['drop'],r['keep']) for r in rows}
    assert len(patch_ids)==info['crops'] and len(keys)==len(rows)
    return rows


def correlation(value,actual):
    mask = np.abs(actual)>THRESHOLD
    if mask.sum()>1 and np.ptp(value[mask])>0:
        x = spearmanr(value[mask],actual[mask]).statistic
        return float(x) if np.isfinite(x) else None
    return None


def fractions(value):
    return dict(harmful=float(np.mean(value>THRESHOLD)),
                helpful=float(np.mean(value< -THRESHOLD)),mean=float(value.mean()))


def audit(rows):
    pair_ids = [r['frame0']+' '+r['frame1'] for r in rows]
    pairs = sorted(set(pair_ids))
    pair_ids = np.array(pair_ids)
    groups = [np.flatnonzero(pair_ids==p) for p in pairs]
    data = {k:np.array([float(r[k]) for r in rows]) for k in
            (*ESTIMATES,'check_interval','check_rgb','check_hit','check_front')}
    assert all(np.isfinite(a).all() for a in data.values())
    rng = np.random.default_rng(190)
    boot = [np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
            for _ in range(1000)]
    out = dict(pairs=len(pairs),candidates=len(rows),counts=dict(Counter(r['edit'] for r in rows)))
    winner = {}
    for name in ('interval','rgb'):
        actual = data['check_'+name]
        result = {}
        for key in ESTIMATES:
            values = data[key]
            corr = correlation(values,actual)
            simulated = [v for i in boot if (v:=correlation(values[i],actual[i])) is not None]
            result[key] = dict(rho=corr,ci=np.quantile(simulated,[.025,.975]).tolist() if simulated else None)
        winner[name] = result
    selected = {}
    length = len(rows)//4
    positions = {key:rankdata(data[key],method='average') for key in ESTIMATES}
    positions['joint'] = np.maximum(positions['interval'],positions['rgb'])
    for key,pred in positions.items():
        # Pick without seeing the validation outcome. Break ties deterministically.
        selected_idx = np.argsort(pred,kind='stable')[:length]
        geo = data['check_interval'][selected_idx]
        rgb = data['check_rgb'][selected_idx]
        selected[key] = dict(interval=fractions(geo),rgb=fractions(rgb),
                             either_harmful=float(np.mean((geo>THRESHOLD)|(rgb>THRESHOLD))),
                             neither_harmful=float(np.mean((geo<=THRESHOLD)&(rgb<=THRESHOLD))))
    difference = []
    for r in boot:
        a = correlation(data['interval'][r],data['check_interval'][r])
        b = correlation(data['spread'][r],data['check_interval'][r])
        if a is not None and b is not None:
            difference.append(a-b)
    return dict(**out,nontrivial=dict(interval=int((abs(data['check_interval'])>THRESHOLD).sum()),
                                     rgb=int((abs(data['check_rgb'])>THRESHOLD).sum())),
                cross_view=winner,quarter=length,selected=selected,
                rho_gain_ci=np.quantile(difference,[.025,.975]).tolist())


def main(src,dst):
    start = perf_counter()
    out = audit(read(src))
    out['seconds'] = perf_counter()-start
    dst.mkdir(parents=True,exist_ok=True)
    with (dst/'audit.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('src',type=Path)
    parser.add_argument('dst',type=Path)
    main(**vars(parser.parse_args()))
