"""Build synchronized GS inputs from E034 IMU poses and E035 RGB/LiDAR only."""
import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation, Slerp

base = Path(sys.argv[1]).resolve()
src = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else base/'COLMAP/E035'
out = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else base/'datasets/mid360/E036'
sparse = out/'sparse/0'
sparse.mkdir(parents=True, exist_ok=True)
(out/'images').mkdir(exist_ok=True)
cal = json.JSONDecoder().raw_decode((out.parent/'calib.json').read_text())[0]
t = cal['results']['T_lidar_camera']
ric = Rotation.from_quat(t[3:]).as_matrix()
tic = np.array(t[:3])+[-0.011,-0.02329,0.04412]
w,h,f = 640,400,700.
v,u = np.indices((h,w))
x,y = (u-w/2)/f,(v-h/2)/f
d = x*x+y*y
k1,k2,p1,p2,k3 = cal['camera']['distortion_coeffs']
fx,fy,cx,cy = cal['camera']['intrinsics']
g = 1+d*(k1+d*(k2+d*k3))
mx = fx*(x*g+2*p1*x*y+p2*(d+2*x*x))+cx
my = fy*(y*g+p1*(d+2*y*y)+2*p2*x*y)+cy
assert mx.min()>=0 and mx.max()<639 and my.min()>=0 and my.max()<511
rays = np.load(src/'rays.npz')
paths = {'lm':'lightning-lm/runs/mid360-0OsNvUfY/imu.tum',
         'fast':'FAST-LIVO2/runs/mid360-qvaD37Ef/imu.tum'}
tracks = {name:np.loadtxt(base/path) for name,path in paths.items()}
rows = [(r['file'],int(r['stamp_ns'])*1e-9+.0004) for r in csv.DictReader((src/'frames.csv').open())]
rows = [(n,s) for n,s in rows if all(a[0,0]<=s<=a[-1,0] for a in tracks.values())]
print(len(rows),rows[0],rows[-1],flush=True)
poses = {}
for tag,a in tracks.items():
    assert np.all(np.diff(a[:,0])>0)
    poses[tag] = Slerp(a[:,0],Rotation.from_quat(a[:,4:]))
    (out/tag).mkdir(exist_ok=True)
(out/'intrinsics.txt').write_text(f'{w} {h} {f} {f} {w/2} {h/2}\n')
(sparse/'cameras.bin').write_bytes(struct.pack('<QiiQQ4d',1,1,1,w,h,f,f,w/2,h/2))
cams = {'lm': [], 'fast': []}
seed = []
for j,(name,s) in enumerate(rows):
    raw = np.asarray(Image.open(src/'images'/name))
    rgb = np.stack([map_coordinates(ch,[my,mx],order=1) for ch in raw.transpose(2,0,1)],axis=-1)
    Image.fromarray(rgb).save(out/'images'/name,compress_level=1)
    cloud = rays[name].astype(float) if name in rays else np.empty((0,4))
    for tag,a in tracks.items():
        times = np.clip(np.r_[s,s+cloud[:,3]*.001],a[0,0],a[-1,0])
        rot = poses[tag](times).as_matrix()
        pos = np.array([np.interp(times,a[:,0],p) for p in a[:,1:4].T]).T
        R = rot[0]@ric
        C = pos[0]+rot[0]@tic
        world = pos[1:]+np.einsum('nij,nj->ni',rot[1:],cloud[:,:3]@ric.T+tic)
        pc = (world-C)@R
        z = pc[:,2]
        uv = np.rint(pc[:,:2]*f/z[:,None]+[w/2,h/2]).astype(int)
        i = np.where((uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)&(z>1)&(z<40))[0]
        i = i[np.argsort(z[i])]
        i = i[np.unique(uv[i,0]+w*uv[i,1],return_index=True)[1]]
        color = rgb[uv[i,1],uv[i,0]]
        data = np.column_stack([world[i],color,uv[i],z[i]]).astype('<f4')
        with (out/tag/(name+'.bin')).open('wb') as stream:
            stream.write(struct.pack('<8di',s,*C,*Rotation.from_matrix(R).as_quat(),len(i)))
            data.tofile(stream)
        q = Rotation.from_matrix(R.T).as_quat()
        cams[tag].append(struct.pack('<i7di',j+1,q[3],*q[:3],*(-R.T@C),1)+name.encode()+bytes(9))
        if tag=='lm' and j%8:
            seed.append(data[:,:6])
    if j%50==0:
        print(j,flush=True)
(out/'frames.txt').write_text(''.join(n+'\n' for n,s in rows))
(out/'train.txt').write_text(''.join(n+'\n' for i,(n,s) in enumerate(rows) if i%8))
(out/'test.txt').write_text(''.join(n+'\n' for i,(n,s) in enumerate(rows) if not i%8))
for tag, camera_rows in cams.items():
    filename = 'images.bin' if tag == 'lm' else 'images_fast.bin'
    (sparse/filename).write_bytes(struct.pack('<Q',len(camera_rows))+b''.join(camera_rows))
p = np.vstack(seed)
p = p[np.unique(np.floor(p[:,:3]/.05),axis=0,return_index=True)[1]]
with (sparse/'points3D.ply').open('wb') as stream:
    stream.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(p)+
                  'property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
    v = np.empty(len(p),dtype=[('xyz','<f4',3),('rgb','u1',3)])
    v['xyz'],v['rgb'] = p[:,:3],p[:,3:]
    v.tofile(stream)
print('seed',len(p))
