"""Validate frozen E232/E239 counts and report depth changes for the fitted maps."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def audit(path):
    runs = path.parent
    report = json.loads((path/'summary.json').read_text())
    old = json.loads((runs/'E239/summary.json').read_text())
    frozen = json.loads((runs/'E242/summary.json').read_text())
    assert all(report[k] == old[k] for k in ('calibration', 'test', 'heldout'))
    assert all(x['gaussians'] == 46388 for x in report['original'].values())
    print({k: v for k, v in report.items() if k not in ('calibration', 'test', 'heldout', 'edits')})
    summaries = defaultdict(Counter)
    for mode in ('removed', 'E232', 'E233', 'fresh'):
        assert report['edits'][mode]['offsets'] == frozen[mode]['offsets']
        expected = {}
        if mode != 'fresh':
            file = 'E233' if mode == 'E233' else 'E232'
            with (runs/'E239'/f'{file}.csv').open(newline='') as stream:
                for row in csv.DictReader(stream):
                    if (row['edit'] == 'removed') != (mode == 'removed') or row['method'] != 'extended':
                        continue
                    mapping = {'all_known_static': 'background', 'unconfirmed_static': 'unconfirmed',
                               'moved_object': 'foreground'}
                    if row['region'] in mapping:
                        h = int(row['hits'])
                        key = (row['frame'], row['layout'], mapping[row['region']])
                        expected[key] = (int(row['rays']), h-int(row['gained'])+int(row['lost']), h)
        totals = defaultdict(Counter)
        seen = set()
        with (path/f'{mode}.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                frame, layout, region, method = (row.pop(k) for k in ('frame', 'layout', 'region', 'method'))
                key = (frame, layout, region)
                assert (key, method) not in seen
                seen.add((key, method))
                peak = float(row.pop('max_excess_mm'))
                v = Counter({k: int(n) for k, n in row.items()})
                assert v['hits'] == v['ref_hits']+v['gained']-v['lost']
                assert v['worse'] == v['later']+v['early_worse']
                assert v['lost'] <= v['worse']
                if mode != 'fresh':
                    assert tuple(v[k] for k in ('rays', 'ref_hits', 'e239_hits')) == expected.get(key, (0, 0, 0))
                for total in [totals[method, region], summaries[method, region]]:
                    total.update(v)
                    total['max_mm'] = max(peak, total['max_mm'])
        assert len(seen) == 72*10*len(report['original'])*(2 if mode == 'removed' else 3)
        print(mode, report['edits'][mode]['wall_s'])
        for (method, region), v in sorted(totals.items()):
            if region == 'background':
                assert v['rays'] == frozen[mode]['bg_rays']
                assert v['worse']-v['new_worse']+v['repaired'] == frozen[mode]['results']['E239']['later']
            elif region == 'foreground' and mode == 'fresh':
                assert v['e239_hits'] == frozen[mode]['fg_hits']['E239']
                assert v['ref_hits'] == frozen[mode]['fg_hits']['E232']
            print(method, region, v['hits'], round(100*v['hits']/v['rays'], 6),
                  'delta', v['hits']-v['e239_hits'], 'worse/later/early/repaired/new/lost',
                  *(v[k] for k in ('worse', 'later', 'early_worse', 'repaired', 'new_worse', 'lost')))
    for key, v in sorted(summaries.items()):
        print(key, dict(v))


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
