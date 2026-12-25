"""Cache near-synchronous MID360 points in the calibrated optical frame."""
from pathlib import Path
import csv
import json
import struct
import numpy as np
from scipy.spatial.transform import Rotation
import rosbag

root = Path('E035')
data = Path('../datasets/mid360')
calib = json.JSONDecoder().raw_decode((data/'calib.json').read_text())[0]
t = calib['results']['T_lidar_camera']
r = Rotation.from_quat(t[3:]).as_matrix()
rows = list(csv.DictReader((root/'frames.csv').open()))
times = np.array([int(row['stamp_ns']) + 400000 for row in rows], dtype=np.int64)
pts = [[] for row in rows]
with rosbag.Bag(str(data/'mid360-outdoor-1.bag')) as bag:
    for _, (_, raw, _, _, _), _ in bag.read_messages(topics=['/livox/lidar'], raw=True):
        _, sec, ns, n = struct.unpack_from('<IIII', raw)
        offset = 16+n
        base, count = struct.unpack_from('<QI', raw, offset)
        assert abs(base-(sec*10**9+ns)) < 10000
        j = np.argmin(abs(times-base-50000000))
        if abs(int(times[j])-base-50000000) > 105000000:
            continue
        cloud = np.frombuffer(raw, dtype=[('dt','<u4'),('p','<f4',3),('attr','u1',3)], offset=offset+20)
        assert len(cloud) == count
        dt = (cloud['dt'].astype(np.int64) + base - times[j])*1e-6
        xyz = (cloud['p']-t[:3]) @ r
        keep = (np.abs(dt)<50) & (xyz[:,2]>1) & (xyz[:,2]<50)
        pts[j].append(np.column_stack((xyz[keep],dt[keep])))
np.savez(root/'rays.npz', **{row['file']:np.vstack(p).astype('f4') for row,p in zip(rows,pts) if p})
print('views', sum(bool(p) for p in pts))
