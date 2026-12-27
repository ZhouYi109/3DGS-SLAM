"""Physical revisit check on the existing ObChange point-splat geometry proxy."""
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

from reveal import budgets, future_planes


TRAIN_DIRECTIONS = ((0, 0, 1), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1))
CHECK_DIRECTIONS = ((1, 1, .75), (-1, 1, .75), (1, -1, .75), (-1, -1, .75))
HIT = math.log(.5)


class PointRays:
    def __init__(self, xyz, labels, direction):
        axis = np.asarray(direction, dtype=float)
        axis /= np.linalg.norm(axis)
        u = np.cross(axis, [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        xy = xyz@np.stack((u, v)).T/.006
        depth = -xyz@axis
        offsets = np.array(list(itertools.product((-1, 0, 1), repeat=2)))
        pixels = np.rint(xy).astype(int)[:, None]+offsets
        code = (pixels[..., 0]*65536+pixels[..., 1]).ravel()
        alpha = (.7*np.exp(-.5*((pixels-xy[:, None])**2).sum(2))).ravel()
        i = np.arange(len(code))//len(offsets)
        order = np.lexsort((depth[i], code))
        code = code[order]
        self.index = i[order]
        self.depth = depth[self.index]
        self.labels = labels[self.index]
        self.step = np.log1p(-alpha[order])
        self.start = np.r_[True, code[1:] != code[:-1]]
        self.ray = self.start.cumsum()-1
        self.n = int(self.ray[-1])+1
        self.total = len(xyz)

    def before(self, step):
        c = np.r_[0., np.cumsum(step)[:-1]]
        return c-c[self.start][self.ray]

    def arrival(self, removed):
        step = self.step*((self.labels & removed) == 0)
        start = self.before(step)
        return (start >= HIT) & (start+step < HIT)

    def scores(self, state):
        step = self.step*((self.labels & state) == 0)
        w = -np.expm1(step)*np.exp(self.before(step))
        return np.bincount(self.index, weights=w*w, minlength=self.total)

    def signature(self, bits):
        exposed = self.arrival(sum(bits))
        surface_z = np.full(self.n, -np.inf)
        surface_z[self.ray[exposed]] = self.depth[exposed]
        front = (self.depth <= surface_z[self.ray]-.018) & (self.labels > 0)
        signature = np.zeros(self.n, dtype=int)
        for bit in bits:
            part = front & (self.labels == bit)
            optical = np.bincount(self.ray[part], weights=-self.step[part], minlength=self.n)
            signature[optical >= .35] |= bit
        return signature[self.ray[exposed]], self.index[exposed]


def old_points(archive, root, old, rows):
    room, visit, plane_idx = old
    prefix = f'{room}/scene{visit}/planes/{plane_idx}/'
    name, = (n for n in archive.namelist() if n.startswith(prefix) and n.endswith('_GT.anno'))
    header, payload = archive.read(name.replace('_GT.anno', '.pcd')).split(b'DATA binary\n', 1)
    count = int(header.split(b'POINTS ')[1].split()[0])
    assert b'SIZE 4 4 4 4 4 4 4 4' in header and not any(payload[count*32:])
    xyz = np.frombuffer(payload, '<f4', count=count*8).reshape(-1, 8)[:, :3].astype(float)
    n = len(rows)
    bits = [1 << j for j in range(n)]
    labels = np.zeros(len(xyz), dtype=int)
    mapping = {item['obj']: bit for item, bit in zip(rows, bits, strict=True)}
    for line in archive.read(name).decode().splitlines():
        fields = line.split()
        indices = [int(v) for v in fields[1:] if v.isdecimal()]
        labels[indices] = mapping.get(fields[0], -1)
    with np.load(root/'objects'/rows[0]['file']) as record:
        plane = record['plane']
    centers = np.array([r['center'] for r in rows])
    lo, hi = centers.min(0)[:2]-.25, centers.max(0)[:2]+.25
    base = (labels == 0) & (np.abs(xyz@plane[:3]+plane[3]) <= .012)
    under = ((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi)).all(1)
    good = np.isfinite(xyz).all(1) & ((base & under) | (labels > 0))
    xyz, labels = xyz[good], labels[good]
    _, keep = np.unique(np.column_stack((np.rint(xyz/.004).astype(np.int64), labels)), axis=0, return_index=True)
    return xyz[keep], labels[keep], plane, (lo, hi), bits


def masks_for(xyz, labels, bits):
    stacks = [PointRays(xyz, labels, v) for v in TRAIN_DIRECTIONS]
    energy = {0: sum(s.scores(0) for s in stacks)}
    signatures = sum(np.bincount(stack.signature(bits)[0], minlength=1 << len(bits)) for stack in stacks)
    pool = [sum(x) for x in itertools.combinations(bits, 2)]
    rng = np.random.default_rng(21101)
    random_pick = rng.choice(pool, len(bits), replace=False).tolist()
    patterns = np.arange(len(signatures))
    pairs = np.array([int(x).bit_count() == 2 for x in patterns])
    residual = np.where(pairs, signatures, 0)
    guide_pool = np.random.default_rng(21101).permutation(pool).tolist()
    guide_pick = []
    for _ in bits:
        scoring = [residual[(p & patterns) == patterns].sum() for p in guide_pool]
        p = guide_pool.pop(int(np.argmax(scoring)))
        guide_pick.append(p)
        residual[(p & patterns) == patterns] = 0
    methods = dict(static=[], single=bits, random=random_pick, witness=guide_pick)
    result = {}
    for mode, chosen in methods.items():
        for state in chosen:
            if state not in energy:
                energy[state] = sum(s.scores(state) for s in stacks)
        rank = np.maximum.reduce([energy[i] for i in (0, *chosen)])
        result[mode] = budgets(energy[0], rank, .5)['exact']
    return result, methods


def align_support(planes, plane, bounds):
    options = []
    for y in planes:
        lo, hi = bounds
        y = y[((y[:, :2] >= lo) & (y[:, :2] <= hi)).all(1)]
        offset = y@plane[:3]+plane[3]
        candidates = np.arange(-.05, .051, .005)
        support = np.abs(offset[:, None]-candidates) <= .012
        i = int(np.argmax(support.sum(0)))
        options.append(y[support[:, i]]-plane[:3]*candidates[i])
    return max(options, key=len, default=np.empty((0, 3)))


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    start = perf_counter()
    archive = zipfile.ZipFile(root/'ObChange.zip')
    items = json.loads((root/'objects/index.json').read_text())
    tables = defaultdict(list)
    tracked = defaultdict(list)
    for row in items:
        tables[row['room'], row['visit'], row['plane']].append(row)
        tracked[row['room'], row['visit'], row['obj']].append(row)
    results, audit = [], []

    @lru_cache(maxsize=2)
    def later_planes(room, visit):
        return list(future_planes(archive, f'{room}/scene{visit}'))

    for key, instances in sorted(tables.items()):
        room, visit, _ = key
        if len(instances) < 4 or len({r['obj'] for r in instances}) != len(instances):
            continue
        xyz, labels, plane, bounds, bits = old_points(archive, root, key, instances)
        if (labels == 0).sum() < 100:
            continue
        masks, plans = masks_for(xyz, labels, bits)
        virtual = [PointRays(xyz, labels, d).signature(bits) for d in CHECK_DIRECTIONS]
        test_visits = sorted({v for candidate, v, _ in tables if candidate == room and v > visit})
        for future in test_visits:
            moved = 0
            for old, bit in zip(instances, bits, strict=True):
                later = tracked[room, future, old['obj']]
                if len(later) == 1 and math.dist(later[0]['center'], old['center']) > .12:
                    moved |= bit
            if moved.bit_count() < 3:
                continue
            support = align_support(later_planes(room, future), plane, bounds)
            if not len(support):
                continue
            physical = cKDTree(support)
            wanted = []
            for layers, ref in virtual:
                required = np.array([int(x).bit_count() >= 2 for x in layers])
                wanted.extend(ref[required & ((layers & moved) == layers)])
            ids = np.unique(wanted).astype(int)
            ids = ids[physical.query(xyz[ids])[0] <= .010]
            audit.append(dict(table=key, revisit=future, moved=moved, witnesses=len(ids), fit_plans=plans))
            if not len(ids):
                continue
            known = xyz[ids]
            for name, chosen in masks.items():
                retained = xyz[chosen[labels[chosen] == 0]]
                distance = cKDTree(retained).query(known)[0]
                results.append(dict(room=room, old=visit, table=key[2], revisit=future, method=name,
                                    count=len(chosen), candidates=len(xyz), witnesses=len(known),
                                    recalled=int((distance <= .010).sum())))
        print(key, len(results), flush=True)
    if results:
        with (out/'recall.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    report = dict(cases=audit, wall_s=perf_counter()-start,
                  total={name: sum(r['recalled'] for r in results if r['method'] == name)
                         for name in ('static', 'single', 'random', 'witness')})
    (out/'summary.json').write_text(json.dumps(report, indent=2))
    print(report['wall_s'], report['total'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    cfg = parser.parse_args()
    main(cfg.root, cfg.output)
