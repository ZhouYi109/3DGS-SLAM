"""Recompute primary comparisons from CSV using only the Python standard library."""
import csv
import json
from collections import defaultdict
from math import log10
from pathlib import Path
from statistics import mean
import sys


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score(items):
    return -10 * log10(sum(float(r['sse']) for r in items) / sum(int(r['pixels']) for r in items))


def write(path, data):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def check(out):
    runs = out / 'runs'
    groups = defaultdict(dict)
    comparison = []
    static = []
    reference = None
    for exp, n, methods in [('E081', 6, 7), ('E084', 6, 6), ('E085', 8, 6)]:
        folder = runs / exp
        summary = json.loads((folder / 'summary.json').read_text())
        if exp == 'E081':
            assert summary['verification'] < 1e-5
            ref_states = summary['states']
        if exp == 'E085':
            assert len(summary['states']) == 8
            assert all(s not in ref_states for s in summary['states'])
        for r in rows(folder / 'metrics.csv'):
            key = exp, float(r.get('ratio', '.5')), float(r.get('noise', 0)), r['method']
            pair = int(r['run']), r['image']
            assert pair not in groups[key]
            groups[key][pair] = r
        ab = exp == 'E084'
        assert sum(k[0] == exp for k in groups) == methods * (1 if ab else 4)
        for key, samples in groups.items():
            if key[0] != exp:
                continue
            _, ratio, noise, method = key
            base = groups[exp, ratio, noise, 'multi' if exp == 'E081' else 'multi_cap']
            assert samples.keys() == base.keys() and len(samples) == n * 166
            assert all(s['pixels'] == base[pair]['pixels'] for pair, s in samples.items())
            if ab and method in ('multi_cap', 'exact'):
                ref = groups['E081', .5, 0, 'multi' if method == 'multi_cap' else 'exact']
                assert all(abs(float(s['sse']) - float(ref[p]['sse'])) < .001 for p, s in samples.items())
            wins = sum(float(r['sse']) < float(base[p]['sse']) for p, r in samples.items())
            by_run = []
            for j in range(n):
                keys = [p for p in samples if p[0] == j]
                assert len(keys) == 166
                by_run.append(score([samples[p] for p in keys]) - score([base[p] for p in keys]))
            comparison.append(dict(experiment=exp, ratio=ratio, offset_m=noise, method=method,
                                   roi_db=score(samples.values()), gain_db=score(samples.values())-score(base.values()),
                                   full_db=-10*log10(mean(float(r['scene']) for r in samples.values())),
                                   layouts_won=sum(x > 0 for x in by_run), layouts=n,
                                   views_won=wins, views=len(samples), layout_gains=json.dumps(by_run)))
    for exp in ('E080', 'E083', 'E084', 'E085'):
        folder = runs / exp
        record = json.loads((folder / 'summary.json').read_text())
        timings = record.get('methods', record)
        for key, row in timings.items():
            if exp == 'E083':
                assert row['differing_rows'] == 0
            expected = 205635 if key == 'full' else 154226 if key.startswith('0.75_') else 102817
            assert row['count'] == expected and row['train'] == 1157
            assert row['calibration'] == (0 if key == 'full' else 97)
            if 'certificate' in row and 'limit' in row['certificate']:
                assert row['certificate']['cost'] <= row['certificate']['limit'] + 1e-9
            filename = 'metrics.csv' if exp in ('E080', 'E083') else 'rgb.csv'
            data = []
            for r in rows(folder / filename):
                prefix = r['ratio'] + '_' if 'ratio' in r else ''
                if prefix + r.get('method', r.get('mode', '')) == key:
                    data.append(r)
            images = {r['image'] for r in data}
            if reference is None:
                reference = images
            assert images == reference and len(data) == len(images) == row['tests'] == 166
            for channel in ('PSNR', 'SSIM', 'LPIPS'):
                assert abs(mean(float(r[channel]) for r in data) - row[channel]) < 1e-5
            static.append(dict(experiment=exp, method=key, **{k: v for k, v in row.items()
                               if k not in ('certificate', 'differing_rows')}))
    for exp in ('E079', 'E082'):
        data = rows(runs / exp / 'metrics.csv')
        summary = json.loads((runs / exp / 'summary.json').read_text())
        for method in {r['method'] for r in data}:
            selected = [r for r in data if r['method'] == method]
            assert len(selected) == len({r['old'] for r in selected}) == 116
            for metric, value in summary[method].items():
                assert abs(mean(float(r[metric]) for r in selected) - value) < 1e-9
    write(out / 'edit.csv', comparison)
    write(out / 'static.csv', static)
    print('Verified', len(comparison), 'edit comparisons and', len(static), 'static runs.')


if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())
