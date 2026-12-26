"""Cache all original RGB frames and ±50 ms LiDAR points from the ROS1 bag."""
import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation

data = Path(sys.argv[1])
out = Path(sys.argv[2])
images = out / "images"
images.mkdir(parents=True, exist_ok=True)
types = get_typestore(Stores.ROS1_NOETIC)
bag = data / "mid360-outdoor-1.bag"
rows = []
with Reader(bag) as reader:
    cams = [c for c in reader.connections if c.topic == "/left_camera/image"]
    for i, (conn, _, raw) in enumerate(reader.messages(connections=cams)):
        msg = types.deserialize_ros1(raw, conn.msgtype)
        assert (msg.encoding, msg.width, msg.height) == ("rgb8", 640, 512)
        name = f"{i:06d}.png"
        stamp = msg.header.stamp
        rows.append((name, i, msg.header.seq, stamp.sec * 10**9 + stamp.nanosec))
        Image.frombytes("RGB", (640, 512), msg.data.tobytes(), "raw", "RGB", msg.step).save(images/name, compress_level=1)
with (out/"frames.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["file", "index", "seq", "stamp_ns"])
    writer.writerows(rows)
print(len(rows), "raw images", flush=True)
times = np.array([row[3] + 400000 for row in rows], dtype=np.int64)
assert np.all(np.diff(times) > 0)
cal = json.JSONDecoder().raw_decode((data/"calib.json").read_text())[0]
t = cal["results"]["T_lidar_camera"]
r = Rotation.from_quat(t[3:]).as_matrix()
dtype = np.dtype([("dt","<u4"), ("p","<f4",3), ("attr","u1",3)])
pts = [[] for _ in rows]
with Reader(bag) as reader:
    lidars = [c for c in reader.connections if c.topic == "/livox/lidar"]
    for _, _, raw in reader.messages(connections=lidars):
        _, sec, ns, frame_len = struct.unpack_from("<IIII", raw)
        off = 16 + frame_len
        base, count = struct.unpack_from("<QI", raw, off)
        assert abs(base - (sec*10**9 + ns)) < 10000
        scan = np.frombuffer(raw, dtype=dtype, offset=off+20)
        assert len(scan) == count
        ts = scan["dt"].astype(np.int64) + base
        if not len(ts):
            continue
        start, end = np.searchsorted(times, [ts.min()-50000000, ts.max()+50000000])
        if start == end:
            continue
        xyz = (scan["p"] - t[:3]) @ r
        valid_z = (xyz[:,2] > 1) & (xyz[:,2] < 50)
        for j in range(start, end):
            delta = ts - times[j]
            keep = (abs(delta) < 50000000) & valid_z
            if keep.any():
                pts[j].append(np.column_stack([xyz[keep], delta[keep]*1e-6]).astype("f4"))
np.savez(out/"rays.npz", **{row[0]:np.vstack(p) for row,p in zip(rows,pts) if p})
print(sum(bool(p) for p in pts), "images with LiDAR support", flush=True)
