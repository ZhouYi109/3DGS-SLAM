"""Prepare fixed-pose RGB-D inputs and a separate held-out depth manifest."""
import argparse
import csv
import json
import shutil
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp


WIDTH, HEIGHT, FOCAL = 640, 480, 525.0
CX, CY = WIDTH / 2, HEIGHT / 2
MIN_DEPTH, MAX_DEPTH = 0.4, 5.0
DEPTH_SCALE = 5000.0


def stamped(index):
    return [(float(t), file) for t, file in
            (line.split() for line in index.read_text().splitlines() if line and not line.startswith('#'))]


def associate(rgb, depth, track, tolerance=0.02):
    candidates = []
    dt = np.array([stamp for stamp, _ in depth])
    for image_index, (stamp, _) in enumerate(rgb):
        right = np.searchsorted(track[:, 0], stamp)
        if right == 0 or right == len(track) or track[right, 0] - track[right-1, 0] > .05:
            continue
        lo, hi = np.searchsorted(dt, [stamp-tolerance, stamp+tolerance])
        candidates.extend((abs(dt[j]-stamp), image_index, j) for j in range(lo, hi))
    used_rgb, used_depth, pairs = set(), set(), []
    for _, i, j in sorted(candidates):
        if i not in used_rgb and j not in used_depth:
            used_rgb.add(i)
            used_depth.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def packet(rgb, depth, rotation, center, index, stride=10):
    offset = index % (stride*stride)
    v, u = np.mgrid[offset//stride:HEIGHT:stride, offset%stride:WIDTH:stride]
    z = depth[v, u]
    valid = (z >= MIN_DEPTH) & (z <= MAX_DEPTH)
    v, u, z = v[valid], u[valid], z[valid]
    cam = np.column_stack(((u + .5 - CX)*z/FOCAL, (v + .5 - CY)*z/FOCAL, z))
    xyz = rotation.apply(cam) + center
    return np.column_stack((xyz, rgb[v, u], u, v, z)).astype('<f4')


def write_seed(path, chunks, voxel=.025):
    points = np.concatenate(chunks)
    _, keep = np.unique(np.floor(points[:, :3]/voxel).astype('i4'), axis=0, return_index=True)
    points = points[keep]
    xyzrgb = np.empty(len(points), dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3)])
    xyzrgb['xyz'], xyzrgb['rgb'] = points[:, :3], points[:, 3:]
    with path.open('wb') as stream:
        stream.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n'
                      'property float x\nproperty float y\nproperty float z\n'
                      'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        xyzrgb.tofile(stream)
    return len(points)


def main(source, output):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    rgb = stamped(source/'rgb.txt')
    depth = stamped(source/'depth.txt')
    track = np.loadtxt(source/'groundtruth.txt')
    pairs = associate(rgb, depth, track)
    times = [rgb[i][0] for i, _ in pairs]
    rotations = Slerp(track[:, 0], Rotation.from_quat(track[:, 4:]))(times)
    centers = np.column_stack([np.interp(times, track[:, 0], t) for t in track[:, 1:4].T])
    sparse = output/'sparse/0'
    for path in (sparse, output/'images', output/'training_packets', output/'test_depth'):
        path.mkdir(parents=True)
    (sparse/'cameras.bin').write_bytes(struct.pack('<QiiQQ4d', 1, 1, 1, WIDTH, HEIGHT, FOCAL, FOCAL, CX, CY))
    cams, seed, manifest = [], [], []
    for j, (i, d) in enumerate(pairs):
        stamp, rgb_file = rgb[i]
        depth_stamp, depth_file = depth[d]
        name = f'{j:06d}.png'
        shutil.copyfile(source/rgb_file, output/'images'/name)
        rot, center = rotations[j], centers[j]
        inv = rot.inv()
        q = inv.as_quat()
        cams.append(struct.pack('<i7di', j+1, q[3], *q[:3], *inv.apply(-center), 1)+name.encode()+bytes(9))
        split = 'train' if j % 8 else 'test'
        manifest.append((name, split, rgb_file, depth_file, stamp, depth_stamp))
        if split == 'test':
            shutil.copyfile(source/depth_file, output/'test_depth'/name)
            continue
        with Image.open(source/rgb_file) as color, Image.open(source/depth_file) as raw_depth:
            z = np.asarray(raw_depth).astype('f4') / DEPTH_SCALE
            samples = packet(np.asarray(color.convert('RGB')), z, rot, center, j)
        if not len(samples):
            raise ValueError(f'No valid training samples for {name}')
        with (output/'training_packets'/(name+'.bin')).open('wb') as stream:
            stream.write(struct.pack('<8di', stamp, *center, *rot.as_quat(), len(samples)))
            samples.tofile(stream)
        seed.append(samples[:, :6])
    (sparse/'images.bin').write_bytes(struct.pack('<Q', len(cams))+b''.join(cams))
    count = write_seed(sparse/'points3D.ply', seed)
    for split in ('train', 'test'):
        (output/f'{split}.txt').write_text(''.join(f'{name}\n' for name, s, *_ in manifest if s == split))
    with (output/'manifest.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame', 'split', 'rgb', 'depth', 'rgb_time', 'depth_time'])
        writer.writerows(manifest)
    info = dict(source=source.name, train=len(seed), test=len(cams)-len(seed), seed=count,
                intrinsics=[FOCAL, FOCAL, CX, CY], depth_scale=DEPTH_SCALE,
                depth_range=[MIN_DEPTH, MAX_DEPTH], preparation_s=time.perf_counter()-start)
    (output/'protocol.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
