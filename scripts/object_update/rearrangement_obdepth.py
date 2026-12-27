"""Verify optical-depth preservation with independently observed ObChange tabletops."""
import argparse
import csv
import itertools
import json
import math
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from rearrangement_obchange import (
    CHECK_DIRECTIONS, TRAIN_DIRECTIONS, PointRays, align_support, old_points,
)
from reveal import budgets, future_planes


COVERAGE = math.log(2.)+.03
RATIOS = (.25, .5)
SEEDS = (21401, 21402, 21403)


def prefix_columns(stack, state, reference, selected):
    hit = ((stack.labels & state) == 0) & (stack.depth <= reference[stack.ray]+.007)
    hit &= selected[stack.ray]
    return stack.index[hit], stack.ray[hit], -stack.step[hit]


def first_surface(stack, state):
    hit = stack.arrival(state)
    ref = np.full(stack.n, np.inf)
    anchor = np.full(stack.n, -1)
    ref[stack.ray[hit]] = stack.depth[hit]
    anchor[stack.ray[hit]] = stack.index[hit]
    return ref, anchor


def constraints(stacks, labels, states):
    cols, rows, tau, weights = [], [], [], []
    row_count = 0
    for state in (0, *states):
        collected = []
        for s in stacks:
            before, _ = first_surface(s, 0)
            reference, anchor = first_surface(s, state)
            valid = anchor >= 0
            if state:
                valid &= (labels[anchor] == 0) & (before < reference-.018)
            if valid.any():
                collected.append((s, reference, valid))
        n = sum(int(valid.sum()) for _, _, valid in collected)
        for s, ref, valid in collected:
            chosen = np.flatnonzero(valid)
            g, r, a = prefix_columns(s, state, ref, valid)
            rows.append(np.searchsorted(chosen, r)+row_count)
            cols.append(g)
            tau.append(a)
            weights.append(np.full(len(chosen), (1. if state else .5)/n))
            row_count += len(chosen)
    return tuple(np.concatenate(v) for v in (cols, rows, tau, weights))


def refine(base, seed, sets):
    col, row, tau, weights = sets
    def total(keep):
        return np.bincount(row, tau*keep[col], minlength=len(weights))
    def loss(keep):
        return weights@np.maximum(COVERAGE-total(keep), 0.)

    kept = seed
    risk = loss(kept)
    trace = [float(risk)]
    for _ in range(5):
        slack = COVERAGE-total(kept)[row]
        needed = np.maximum(slack, 0.)
        delta = np.where(kept[col], np.maximum(slack+tau, 0.)-needed, np.minimum(needed, tau))
        gain = np.bincount(col, delta*weights[row], minlength=len(base))
        positive = gain[gain > 0.]
        if not len(positive):
            break
        pivot = np.quantile(positive, .75)
        best, least = kept, risk
        for inertia in (.25, .8, 2.5):
            proposal = np.zeros_like(kept)
            proposed = budgets(base, gain+inertia*pivot*kept, (int(kept.sum())+.001)/len(base))['exact']
            proposal[proposed] = True
            measured = loss(proposal)
            if measured < least-1e-8:
                best, least = proposal, measured
        if least == risk:
            break
        kept, risk = best, least
        trace.append(float(risk))
    return kept, trace


def plans_for(stacks, bits, labels):
    base = sum(s.scores(0) for s in stacks)
    size = len(base)
    weak = np.zeros(size, dtype=bool)
    weak[np.argsort(-base, kind='stable')[:size//2]] = True
    scores = np.zeros(1 << len(bits))
    for stack in stacks:
        signatures, _ = stack.signature(bits)
        ref, anchor = first_surface(stack, sum(bits))
        valid = anchor >= 0
        g, r, a = prefix_columns(stack, sum(bits), ref, valid)
        assigned = np.bincount(r, a*weak[g], minlength=stack.n)
        scores += np.bincount(signatures, np.maximum(COVERAGE-assigned[valid], 0.), minlength=len(scores))
    pool = [sum(x) for x in itertools.combinations(bits, 2)]
    residual = np.random.default_rng(SEEDS[0]).permutation(pool).tolist()
    residual.sort(key=lambda state: -scores[state])
    plans = dict(static=[], single=bits, residual=residual[:len(bits)], envelope=[sum(bits)])
    for i, seed in enumerate(SEEDS, 1):
        plans[f'random_{i}'] = np.random.default_rng(seed).choice(pool, len(bits), replace=False).tolist()
    energy = {0: base}
    output, audit = {}, {}
    for method, states in plans.items():
        for state in states:
            if state not in energy:
                energy[state] = sum(s.scores(state) for s in stacks)
        rank = np.maximum.reduce([energy[i] for i in (0, *states)])
        active = constraints(stacks, labels, states)
        for ratio in RATIOS:
            seed = np.zeros(size, dtype=bool)
            seed[budgets(base, rank, ratio)['exact']] = True
            better, trace = refine(base, seed, active)
            output[ratio, method] = seed
            output[ratio, method+'_cover'] = better
            audit[f'{ratio}_{method}'] = dict(states=states, loss=trace, count=int(better.sum()))
    return output, audit


def summarize(rows):
    totals = defaultdict(lambda: dict(witnesses=0, cases=0, within4=0, within7=0, within10=0, capped_mm=0.))
    for row in rows:
        t = totals[f"{row['ratio']}_{row['method']}"]
        t['cases'] += 1
        for k in ('witnesses', 'within4', 'within7', 'within10', 'capped_mm'):
            t[k] += row[k]
    return dict(totals)


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    start = perf_counter()
    archive = zipfile.ZipFile(root/'ObChange.zip')
    items = json.loads((root/'objects/index.json').read_text())
    tables, tracked = defaultdict(list), defaultdict(list)
    for row in items:
        tables[row['room'], row['visit'], row['plane']].append(row)
        tracked[row['room'], row['visit'], row['obj']].append(row)

    @lru_cache(maxsize=2)
    def later_planes(room, visit):
        return list(future_planes(archive, f'{room}/scene{visit}'))

    rows, audit = [], []
    for key, instances in sorted(tables.items()):
        room, visit, _ = key
        if len(instances) < 4 or len({r['obj'] for r in instances}) != len(instances):
            continue
        events = []
        for future in sorted({v for r, v, _ in tables if r == room and v > visit}):
            moved = 0
            for i, item in enumerate(instances):
                dest = tracked[room, future, item['obj']]
                if len(dest) == 1 and math.dist(dest[0]['center'], item['center']) > .12:
                    moved |= 1 << i
            if moved.bit_count() >= 3:
                events.append((future, moved))
        if not events:
            continue
        xyz, labels, plane, bounds, bits = old_points(archive, root, key, instances)
        if (labels == 0).sum() < 100:
            continue
        stacks = [PointRays(xyz, labels, v) for v in TRAIN_DIRECTIONS]
        masks, fitted = plans_for(stacks, bits, labels)
        virtual = [PointRays(xyz, labels, v).signature(bits) for v in CHECK_DIRECTIONS]
        for future, moved in events:
            physical = align_support(later_planes(room, future), plane, bounds)
            if not len(physical):
                continue
            wanted = []
            for layers, ref in virtual:
                joint = np.array([int(x).bit_count() >= 2 for x in layers])
                wanted.extend(ref[joint & ((layers & moved) == layers)])
            ids = np.unique(wanted).astype(int)
            distance, neighbor = cKDTree(physical).query(xyz[ids])
            target = physical[np.unique(neighbor[distance <= .010])]
            if not len(target):
                continue
            for (ratio, method), kept in masks.items():
                retained = xyz[kept & (labels == 0)]
                error = cKDTree(retained).query(target)[0]
                rows.append(dict(room=room, visit=visit, table=key[2], later=future,
                                 ratio=ratio, method=method, retained=int(kept.sum()), witnesses=len(target),
                                 within4=int((error <= .004).sum()), within7=int((error <= .007).sum()),
                                 within10=int((error <= .010).sum()), capped_mm=float(np.minimum(error, .03).sum()*1000)))
        audit.append(dict(key=key, events=events, fitted=fitted))
        print(key, len(rows), flush=True)
    with (out/'recall.csv').open('w', newline='') as f:
        output = csv.DictWriter(f, list(rows[0]))
        output.writeheader()
        output.writerows(rows)
    report = dict(totals=summarize(rows), audit=audit, wall_s=perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    cfg = parser.parse_args()
    main(cfg.root, cfg.output)
