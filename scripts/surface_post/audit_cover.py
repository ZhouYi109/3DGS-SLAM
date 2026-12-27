"""Check the local MID360 archive and export paired summary rows without Torch."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def metrics(folder):
    with (folder/'metrics.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def main(root):
    runs = root/'runs'
    ref = metrics(root.parent/'InfiniSplat-v2/runs/E072')
    images = [v['image'] for v in ref]
    assert len(set(images))==len(images)==992
    edges,planes = {},{}
    for target,ids,name in [(edges,[129,135,144,148,152],'audit'),(planes,[139,143,147,151],'planes')]:
        for i in ids:
            info = json.loads((runs/f'E{i}'/(name+'.json')).read_text())
            for k,v in info['results'].items():
                if k in target:
                    assert target[k]==v
                target[k] = v
    table = []
    for i in [119,120,126,127,128,130,131,132,133,137,138,140,141,142,145,146,149,150]:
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
        table.append(row)
    with (root/'cover.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print('Verified',len(table),'runs x',len(images),'test frames')


if __name__=='__main__':
    main(Path(sys.argv[1]))
