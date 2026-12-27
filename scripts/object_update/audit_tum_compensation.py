"""Check fixed-count exchange against both frozen TUM references on the CPU."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(root, run):
    result = {}
    with (root/f'{run}.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row.pop(k) for k in ('frame', 'layout', 'edit', 'region', 'method'))
            assert key not in result
            result[key] = Counter({k: int(v) for k, v in row.items()})
    return result


def audit(root, reference):
    info = json.loads((root/'summary.json').read_text())
    old = json.loads((reference/'summary.json').read_text())
    assert all(info[k] == old[k] for k in ('calibration', 'test', 'heldout'))
    methods = set(info['original'])
    results = defaultdict(lambda: defaultdict(Counter))
    for run in ('E232', 'E233'):
        assert info['edits'][run]['offsets_m'] == old['edits'][run]['offsets_m']
        previous = read_rows(reference, run)
        current = read_rows(root, run)
        common = {k[:-1] for k in previous}
        assert common == {k[:-1] for k in current if k[3] != 'unconfirmed_static'}
        assert len(current) == len({k[:-1] for k in current})*len(methods)
        for (*key, method), row in current.items():
            assert method in methods
            for prefix, control in [('', 'adaptive'), ('second_', 'anchored')]:
                base = current[(*key, control)]
                assert row['rays'] == base['rays']
                assert row['hits'] - row[prefix+'gained'] + row[prefix+'lost'] == base['hits']
                assert row[prefix+'later'] >= row[prefix+'lost']
                if key[-1] != 'unconfirmed_static':
                    frozen = previous[(*key, control)]
                    assert all(frozen[k] == base[k] for k in ('rays', 'hits', 'gained', 'lost', 'later'))
            region = key[-1]
            if region == 'moved_object':
                region += '_A' if run == 'E232' else '_B'
            results[method][region].update(row)
    for method, groups in results.items():
        if method in ('adaptive', 'anchored'):
            continue
        bg = groups['all_known_static']
        assert bg['rays'] == 28870670
        matched = all(groups[k]['hits'] >= results['anchored'][k]['hits']
                      for k in ('moved_object_A', 'moved_object_B'))
        passed = info['original'][method]['gaussians'] == 46388 and not bg['later'] and matched
        print(method, 'matched both foreground totals', matched, 'passed', passed)
        for name, row in sorted(groups.items()):
            print(' ', name, 'hits', row['hits'], '/', row['rays'], 'E232 + / - / later',
                  row['gained'], row['lost'], row['later'], 'E237 + / - / later',
                  row['second_gained'], row['second_lost'], row['second_later'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('experiments', nargs='+')
    args = parser.parse_args()
    for name in args.experiments:
        print(name)
        audit(args.runs/name, args.runs/'E237')
