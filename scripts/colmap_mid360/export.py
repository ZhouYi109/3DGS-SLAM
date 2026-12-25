"""Export camera-to-world poses and IMU poses with one post-SfM LiDAR scale."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pycolmap as c
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

root = Path('E035')
dataset = Path('../datasets/mid360')
frames = list(csv.DictReader((root/'frames.csv').open()))
stamp = {r['file']: int(r['stamp_ns'])*1e-9 for r in frames}
model_dir = Path(sys.argv[1]) if len(sys.argv)>1 else root/'sparse/0'
out = model_dir.parent.parent/'poses' if len(sys.argv)<3 else Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
model = c.Reconstruction(model_dir)
images = sorted(model.images.values(), key=lambda m: m.name)
print(model.summary(), flush=True)
clouds = np.load(root/'rays.npz')
ratios = []
for image in images:
    m = image.cam_from_world().matrix()
    points = [pt for pt in image.get_observation_points2D()
              if model.point3D(pt.point3D_id).track.length() >= 4 and model.point3D(pt.point3D_id).error < 1.5]
    if len(points) < 10 or image.name not in clouds:
        continue
    depths = np.array([m[2,:3] @ model.point3D(pt.point3D_id).xyz + m[2,3] for pt in points])
    xy = np.stack([pt.xy for pt in points])
    cloud = clouds[image.name]
    # Compare depth in the camera frame. Reject discontinuities and distant neighbours.
    uv = image.camera.img_from_cam(cloud[:,:3])
    keep = np.all(np.isfinite(uv),axis=1) & (np.abs(uv[:,0]-320)<322) & (np.abs(uv[:,1]-256)<258)
    if keep.sum() < 6:
        continue
    cloud = cloud[keep]
    d, i = cKDTree(uv[keep]).query(xy, k=3)
    z = cloud[i,2]
    ok = (d[:,0] <= 4.) & (d[:,2] <= 12.) & (z.max(axis=1)<1.12*z.min(axis=1)) & (depths>0)
    for j in np.where(ok)[0]:
        ratios.append([int(image.name[:-4]), np.median(z[j])/depths[j], d[j,0], abs(cloud[i[j,0],3])])

a = np.array(ratios)
def estimates(a):
    return np.array([(ix,len(b),np.median(b)) for ix in np.unique(a[:,0])
                     if len(b:=a[a[:,0]==ix,1])>=8])
samples = estimates(a)
if len(samples)<15:
    raise ValueError('Insufficient depth support for a scale')
scale = np.median(samples[:,2])
strict = estimates(a[(a[:,2]<3) & (a[:,3]<25)])
np.savetxt(out/'scale_by_frame.csv',samples,fmt='%d,%d,%.10f',header='frame,support,metres_per_unit',comments='')
print('depths, views, scale:',len(a),len(samples),scale,flush=True)
t = json.JSONDecoder().raw_decode((dataset/'calib.json').read_text())[0]['results']['T_lidar_camera']
Tic = np.eye(4)
Tic[:3,:3] = Rotation.from_quat(t[3:]).as_matrix()
Tic[:3,3] = np.array(t[:3]) + [-0.011,-0.02329,0.04412]
Twc = np.array([np.vstack([im.cam_from_world().inverse().matrix(), [0,0,0,1]]) for im in images])
ts = np.array([stamp[im.name] for im in images])
def save(name, times, poses):
    q = Rotation.from_matrix(poses[:,:3,:3]).as_quat()
    for i in range(1,len(q)):
        if q[i] @ q[i-1]<0:
            q[i] *= -1
    np.savetxt(out/(name+'.tum'), np.column_stack([times,poses[:,:3,3],q]),fmt='%.9f')

def stats(poses):
    p = poses[:,:3,3]
    R = Rotation.from_matrix(poses[-1,:3,:3])
    return dict(xyz_m=p[-1].tolist(),distance_m=float(np.linalg.norm(p[-1])),
                path_m=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),
                rpy_deg=R.as_euler('xyz',degrees=True).tolist(),angle_deg=float(np.degrees(R.magnitude())))

save('camera_raw', ts, Twc)
Twc[:,:3,3] *= scale
cam = np.linalg.inv(Twc[0]) @ Twc
imu = Twc @ np.linalg.inv(Tic)
imu = np.linalg.inv(imu[0]) @ imu
save('camera_m',ts,cam)
save('imu_m',ts+0.0004,imu)
missing = sorted(set(stamp)-{m.name for m in images})
summary = dict(selected=len(stamp), registered=len(images), missing=missing,
    start=images[0].name,end=images[-1].name,duration=float(ts[-1]-ts[0]),
    points=model.num_points3D(),mean_reprojection_px=model.compute_mean_reprojection_error(),
    scale_m_per_unit=float(scale),depth_samples=len(a),scale_views=len(samples),
    scale_quartiles=np.percentile(samples[:,2],[25,50,75]).tolist(),
    scale_by_quarter=[float(np.median(k[:,2])) for k in np.array_split(samples,4)],
    strict_scale=float(np.median(strict[:,2])) if len(strict)>10 else None,
    camera=stats(cam),imu=stats(imu))
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(summary)
