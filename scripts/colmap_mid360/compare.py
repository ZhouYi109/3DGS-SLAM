"""Compare IMU motions on the common sampled timestamps without trajectory fitting."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

out = Path(sys.argv[1])
tracks = {
    'COLMAP': np.loadtxt(out/'imu_m.tum'),
    'FAST': np.loadtxt('../FAST-LIVO2/runs/mid360-qvaD37Ef/imu.tum'),
    'Lightning': np.loadtxt('../lightning-lm/runs/mid360-0OsNvUfY/imu.tum'),
}
t = tracks['COLMAP'][:,0]
for a in tracks.values():
    assert np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)
    assert np.allclose(np.linalg.norm(a[:,4:],axis=1),1,atol=1e-4)
    t = t[(t>=a[0,0]) & (t<=a[-1,0])]
results = dict(start=t[0], end=t[-1], samples=len(t))
cols = [t]
header = ['timestamp']
lines = []
colors = ['#aa3628','#117967','#3349bd']
for (name,a),color in zip(tracks.items(),colors):
    r = Slerp(a[:,0],Rotation.from_quat(a[:,4:]))(t)
    p = np.column_stack([np.interp(t,a[:,0],v) for v in a[:,1:4].T])
    p = r[0].inv().apply(p-p[0])
    r = r[0].inv()*r
    if name == 'COLMAP':
        ref, rot = p, r
    step = np.linalg.norm(np.diff(p,axis=0),axis=1)
    results[name] = dict(xyz_m=p[-1].tolist(),distance_m=np.linalg.norm(p[-1]),
        rpy_deg=r[-1].as_euler('xyz',degrees=True).tolist(),
        angle_deg=np.degrees(r[-1].magnitude()),path_m=step.sum(),max_step_m=step.max(),
        endpoint_gap_to_colmap_m=np.linalg.norm(p[-1]-ref[-1]),
        rotation_gap_to_colmap_deg=np.degrees((rot[-1].inv()*r[-1]).magnitude()))
    cols.extend([p,r.as_quat()])
    header.extend(name+'_'+x for x in 'x y z qx qy qz qw'.split())
    lines.append((name,color,p))
np.savetxt(out/'common.csv',np.column_stack(cols),fmt='%.9f',delimiter=',',header=','.join(header),comments='')
s = json.dumps(results,indent=2)
(out/'common.json').write_text(s)
print(s)

xy = np.vstack([p[:,:2] for _,_,p in lines])
center = (xy.min(0)+xy.max(0))/2
scale = min([820,515]/np.maximum(1,np.ptp(xy,axis=0)))
def screen(p):
    return (p-center)*[scale,-scale]+[465,353]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="680" style="background:white;font:16px Arial">',
       '<text x="40" y="32" font-size="22">E035   |   Initial IMU frame, X vs Y (m)</text>']
for k in range(-200,201,10):
    x,y = screen([k,k])
    if 40<x<890:
        svg.append(f'<path d="M{x} 90v530" stroke="#ddd"/><text x="{x}" y="646">{k}</text>')
    if 90<y<620:
        svg.append(f'<path d="M40 {y}h860" stroke="#ddd"/><text x="4" y="{y}">{k}</text>')
for i,(name,color,p) in enumerate(lines):
    points = ' '.join(f'{x:.2f},{y:.2f}' for x,y in screen(p[:,:2]))
    x,y = screen(p[-1,:2])
    svg.append(f'<text x="{40+i*285}" y="68" fill="{color}">{name}   |   {results[name]["distance_m"]:.3f} m net (3D)</text>'
               f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{3-i*.6}"/>'
               f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
(out/'tracks.svg').write_text('\n'.join(svg+['</svg>']))
