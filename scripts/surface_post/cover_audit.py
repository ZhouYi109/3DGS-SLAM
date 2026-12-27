"""Evaluate disjoint test scans after training. Never import from the optimizer."""
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from edge_audit import jumps, load, check


def main(out,ids):
    start = perf_counter()
    base = Path('runs/E086')
    z = load(base/'lidar.pt').numpy()
    pairs = jumps(z)
    target = z[np.isfinite(z)]
    report = {}
    for key in ['E072','E119','E120',*ids]:
        d = Path('runs')/key
        file = base/'E072.pt' if key=='E072' else d/'depth.pt'
        metrics = check(file,pairs,target)
        pred,alpha,_ = load(file).numpy().T
        ok = alpha>=.85
        ratio = pred[ok]/target[ok]
        metrics.update(both_count=round(metrics['pairs']*metrics['both']),
                       median_bias=float(np.median(ratio)-1),
                       near_outlier=float((ratio<.95).mean()),far_outlier=float((ratio>1.05).mean()))
        if key!='E072':
            p = load(d/'map.pt')
            s = p['scale'].numpy()
            info = json.loads((d/'summary.json').read_text())
            assert len(s)==info['count'] and (s>0).all()
            assert np.allclose(np.linalg.norm(p['quat'].numpy(),axis=1),1,atol=1e-5)
            shape = np.sort(s,axis=1)
            metrics.update(median_ratio=float(np.median(shape[:,0]/shape[:,1])),
                           median_short_mm=float(np.median(shape[:,0])*1000))
        print(key,metrics['both_count'],round(metrics['median_bias'],4),round(metrics['support5'],4))
        report[key] = metrics
    dest = Path('runs')/out
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'audit.json').write_text(json.dumps(dict(results=report,seconds=perf_counter()-start),indent=2))


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
