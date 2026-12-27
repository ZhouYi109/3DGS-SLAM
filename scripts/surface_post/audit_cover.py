"""Check the local MID360 archive and export paired summary rows without Torch."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def metrics(folder):
    with (folder/'metrics.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def main(root,exchange=False):
    runs = root/'runs'
    ref = metrics(root.parent/'InfiniSplat-v2/runs/E072')
    images = [v['image'] for v in ref]
    assert len(set(images))==len(images)==992
    edges,planes = {},{}
    tests = [119,120,126,127,128,130,131,132,133,137,138,140,141,142,145,146,149,150]
    edge_ids,plane_ids = [129,135,144,148,152],[139,143,147,151]
    if exchange:
        tests = [149,150,153,154,155,158,159,160,161,164,165,168,169,170,173,174,178,179,183,184]
        edge_ids,plane_ids = [157,163,167,172,176,181,186],[156,162,166,171,175,180,185]
        footprints = json.loads((runs/'E177/footprints.json').read_text())
        for key in ('E182','E187'):
            full = json.loads((runs/key/'footprints.json').read_text())
            assert all(footprints[k]==full[k] for k in ('probes','extent_mm','peak_min'))
            footprints['results'].update(full['results'])
        assert footprints['probes']==33727 and footprints['extent_mm']==[25,50,100]
        paired = {k:metrics(runs/k) for k in ('E149','E150')}
    for target,ids,name in [(edges,edge_ids,'audit'),(planes,plane_ids,'planes')]:
        for i in ids:
            info = json.loads((runs/f'E{i}'/(name+'.json')).read_text())
            for k,v in info['results'].items():
                if k in target:
                    assert target[k]==v
                target[k] = v
    table = []
    for i in tests:
        key = f'E{i}'
        m = json.loads((runs/key/'summary.json').read_text())
        values = metrics(runs/key)
        assert [v['image'] for v in values]==images
        for n in ('SSIM','PSNR','LPIPS'):
            assert abs(mean(float(v[n]) for v in values)-m[n])<1e-6
        e,g = edges[key],m['geometry']
        assert e['pairs']==8910 and abs(e['support5']-g['inlier'])<1e-6
        assert g['returns']==1090639 and m['keys']==331 and m['tests']==992
        row = dict(exp=key,**{n:m[n] for n in ['keys','tests','build_s','test_s','wall_s',
                        'PSNR','SSIM','LPIPS','count']},cold=m.get('cold',False),
                   from_input_s=m.get('from_input_s',''),median=g['median'],inlier=g['inlier'],
                   rmse_m=g['rmse_m'],coverage=g['coverage'],both=e['both_count'],**planes[key],
                   better_psnr_vs_E072=sum(float(v['PSNR'])>float(r['PSNR']) for v,r in zip(values,ref)))
        if exchange:
            control = paired['E149' if m['count']==150000 else 'E150']
            assert [r['image'] for r in control]==images
            history = m['details'].get('exchange',{}).get('history',[])
            for h in history:
                assert 0<=h['accepted']<=h['offers']<=m['count']
                if h['accepted']:
                    lam = m['details']['exchange'].get('surface',0.)
                    assert h['before']-h['after']+lam*(h.get('surface_after',0)-h.get('surface_before',0))>0
            row.update(swap_events=sum(h['accepted'] for h in history))
            for mm,rate in zip((25,50,100),footprints['results'][key]['coverage'],strict=True):
                row[f'supported_{mm}mm'] = rate
            improvements = [[sign*(float(v[k])-float(c[k])) for k,sign in
                             [('PSNR',1),('SSIM',1),('LPIPS',-1)]] for v,c in zip(values,control,strict=True)]
            row.update(psnr_wins=sum(d[0]>0 for d in improvements),
                       all_wins=sum(min(d)>0 for d in improvements))
        table.append(row)
    with (root/('exchange.csv' if exchange else 'cover.csv')).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print('Verified',len(table),'runs x',len(images),'test frames')


if __name__=='__main__':
    main(Path(sys.argv[1]),'--exchange' in sys.argv[2:])
