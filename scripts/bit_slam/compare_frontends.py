"""Compare timestamped TUM poses in the two initial IMU frames. Requires NumPy."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    a = np.loadtxt(path)
    if (a.ndim != 2 or a.shape[1] != 8 or not np.isfinite(a).all()
            or not (np.diff(a[:, 0]) > 0).all()):
        raise ValueError(f"Invalid TUM trajectory: {path}")
    norm = np.linalg.norm(a[:, 4:], axis=1)
    if np.max(np.abs(norm - 1)) > 0.001:
        raise ValueError("Invalid quaternion norm")
    a[:, 4:] /= norm[:, None]
    return a


def rotation(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def interpolate(a, t):
    if not a[0, 0] <= t <= a[-1, 0]:
        raise ValueError("Time outside data range")
    j = int(np.clip(np.searchsorted(a[:, 0], t), 1, len(a)-1))
    x, y = a[j-1], a[j]
    u = (t-x[0]) / (y[0]-x[0])
    q, r = x[4:], y[4:]
    if q @ r < 0:
        r = -r
    theta = np.arccos(np.clip(q @ r, 0, 1))
    v = (1-u)*q + u*r if theta < 1e-6 else np.sin((1-u)*theta)*q + np.sin(u*theta)*r
    return (1-u)*x[1:4] + u*y[1:4], rotation(v/np.linalg.norm(v))


def describe(p, r):
    rpy = np.degrees([np.arctan2(r[2, 1], r[2, 2]),
                      np.arcsin(np.clip(-r[2, 0], -1, 1)),
                      np.arctan2(r[1, 0], r[0, 0])])
    return dict(xyz_m=p.tolist(), distance_m=float(np.linalg.norm(p)), rpy_deg=rpy.tolist(),
                angle_deg=float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2, -1, 1)))))


def evaluate(a, times):
    p0, r0 = interpolate(a, times[0])
    poses = [interpolate(a, t) for t in times]
    xyz = np.array([r0.T @ (p-p0) for p, _ in poses])
    rel = r0.T @ poses[-1][1]
    stats = describe(xyz[-1], rel)
    stats.update(samples=len(a), first=a[0].tolist(), last=a[-1].tolist(),
                 max_gap_s=float(np.diff(a[:, 0]).max()),
                 path_m=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()))
    return xyz, rel, stats


def compare(fast, lightning, out):
    a, b = read(fast), read(lightning)
    start, end = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
    if end <= start:
        raise ValueError("No overlap")
    ts = np.r_[start, a[(a[:, 0] > start) & (a[:, 0] < end), 0], end]
    x, r, f = evaluate(a, ts)
    y, s, l = evaluate(b, ts)
    out.mkdir(exist_ok=True, parents=True)
    np.savetxt(out/'aligned.csv', np.column_stack((ts, x, y)), delimiter=',', fmt='%.9f',
               header='time,fast_x,fast_y,fast_z,lightning_x,lightning_y,lightning_z', comments='')
    report = dict(start=float(start), end=float(end), duration=float(end-start),
                  fast=f, lightning=l, difference=describe(y[-1]-x[-1], r.T @ s))
    text = json.dumps(report, indent=2, allow_nan=False)
    (out/'poses.json').write_text(text+'\n', encoding='utf8')
    print(text)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('fast', 'lightning', 'out'):
        cli.add_argument(arg, type=Path)
    compare(**vars(cli.parse_args()))
