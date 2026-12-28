"""Replay a physical ObChange revisit with recorded poses and annotated objects."""

import argparse
import json
import struct
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from sparse_revisit import Camera, Projection, match_coverage, pool, score_curve, score_updates, write_csv


def fields(data):
    i, result = 0, {}
    while i < len(data):
        size, = struct.unpack_from('<I', data, i)
        name, value = data[i + 4:i + 4 + size].split(b'=', 1)
        result[name] = value
        i += 4 + size
    return result


def records(parts):
    data = bytearray()
    for part in parts:
        data.extend(part)
        i = 0
        while len(data) - i >= 8:
            size, = struct.unpack_from('<I', data, i)
            header_end = i + 4 + size
            if header_end + 4 > len(data):
                break
            payload_size, = struct.unpack_from('<I', data, header_end)
            end = header_end + 4 + payload_size
            if end > len(data):
                break
            yield fields(bytes(data[i + 4:header_end])), bytes(data[header_end + 4:end])
            i = end
        del data[:i]


def decompress_member(path, max_bytes):
    with path.open('rb') as stream:
        if path.stat().st_size < max_bytes:
            raise ValueError(f'Incomplete compressed prefix in {path}')
        header = struct.unpack('<4s5H3I2H', stream.read(30))
        if header[0] != b'PK\x03\x04' or header[3] != 8:
            raise ValueError(f'Expected a deflated ZIP member at {path}')
        stream.seek(30 + header[-2] + header[-1])
        decoder = zlib.decompressobj(-15)
        first = decoder.decompress(stream.read(1048576))
        if not first.startswith(b'#ROSBAG V2.0\n'):
            raise ValueError(f'Expected ROS bag 2.0 in {path}')
        yield first[13:]
        while stream.tell() < max_bytes:
            yield decoder.decompress(stream.read(min(2**20, max_bytes - stream.tell())))


def string(data, i):
    n, = struct.unpack_from('<I', data, i)
    return data[i + 4:i + 4 + n].decode().strip('/'), i + 4 + n


def header(data, i):
    _, sec, ns = struct.unpack_from('<III', data, i)
    frame, end = string(data, i + 12)
    return sec + ns * 1.e-9, frame, end


def transform_records(payload):
    n, = struct.unpack_from('<I', payload)
    i = 4
    for _ in range(n):
        stamp, parent, i = header(payload, i)
        child, i = string(payload, i)
        yield parent, child, stamp, struct.unpack_from('<7d', payload, i)
        i += 56


def camera_transform(transforms, frame, times):
    parents = {c: p for p, c in transforms}
    matrix = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    visited = set()
    while frame != 'map':
        if frame not in parents or frame in visited:
            raise ValueError(f'No camera-to-map transform for {frame}')
        visited.add(frame)
        parent = parents[frame]
        unique, indices = np.unique([t for t, _ in transforms[parent, frame]], return_index=True)
        values = np.array([values for _, values in transforms[parent, frame]])[indices]
        step = np.broadcast_to(np.eye(4), matrix.shape).copy()
        if len(unique) == 1:
            step[:, :3, 3] = values[0, :3]
            step[:, :3, :3] = Rotation.from_quat(values[0, 3:]).as_matrix()
        else:
            t = np.clip(times, unique[0], unique[-1])
            step[:, :3, 3] = np.column_stack([np.interp(t, unique, v) for v in values[:, :3].T])
            step[:, :3, :3] = Slerp(unique, Rotation.from_quat(values[:, 3:]))(t).as_matrix()
        matrix = step @ matrix
        frame = parent
    return matrix


def capture(path, max_bytes):
    transforms, conns = defaultdict(list), {}
    times, depths, params = [], [], None
    for outer, chunk in records(decompress_member(path, max_bytes)):
        if outer[b'op'] != b'\x05':
            continue
        if outer[b'compression'] != b'none':
            raise ValueError('This reader expects uncompressed ROS bag chunks')
        for msg, payload in records([chunk]):
            op = msg[b'op']
            if op == b'\x07':
                conns[msg[b'conn']] = msg[b'topic'].decode()
            if op != b'\x02':
                continue
            topic = conns[msg[b'conn']]
            if topic in ('/tf', '/tf_static'):
                for parent, child, stamp, value in transform_records(payload):
                    transforms[parent, child].append((stamp, value))
            elif topic.endswith('/camera_info') and params is None:
                _, _, i = header(payload, 0)
                _, j = string(payload, i + 8)
                n, = struct.unpack_from('<I', payload, j)
                params = np.array(struct.unpack_from('<12d', payload, j + 4 + 8 * (n + 18))).reshape(3, 4)
            elif topic.endswith('/depth_registered/image_raw'):
                when, frame, i = header(payload, 0)
                if times and when - times[-1] < .22:
                    continue
                size = struct.unpack_from('<II', payload, i)
                enc, j = string(payload, i + 8)
                if size != (480, 640) or enc != '16UC1' or payload[j]:
                    raise ValueError(f'Unexpected depth encoding {size}, {enc}')
                step, n = struct.unpack_from('<II', payload, j + 1)
                if step != 1280 or n != 640 * 480 * 2:
                    raise ValueError(f'Unexpected depth strides {step}, bytes {n}')
                depth = np.frombuffer(payload, dtype='<u2', count=n // 2, offset=j + 9)
                depth = depth.reshape(size)[::4, ::4].ravel().astype(float) / 1000.
                depths.append(np.where(depth > .25, depth, np.inf))
                times.append(when)
    if params is None or len(times) < 20 or np.any(params[[0, 1], [0, 1]] <= 0):
        raise ValueError(f'Depth capture or calibration incomplete in {path}')
    times = np.asarray(times)
    poses = camera_transform(transforms, frame, times)
    return times, np.stack(depths), poses, params[[0, 1], [0, 1]] / 4, params[:2, 2] / 4


def annotations(root, visit, ids, room, plane=0):
    source = f'{room}/scene{visit}/planes/{plane}/'
    with zipfile.ZipFile(root / 'ObChange.zip') as archive:
        ann, = [n for n in archive.namelist() if n.startswith(source) and n.endswith('_GT.anno')]
        head, cloud = archive.read(ann.replace('_GT.anno', '.pcd')).split(b'DATA binary\n', 1)
        n = int(head.split(b'POINTS ')[1].split()[0])
        points = np.frombuffer(cloud, '<f4', count=n * 8).reshape(-1, 8)[:, :3]
        labels = np.zeros(n, dtype=int)
        for line in archive.read(ann).decode().splitlines():
            name, *idx, _ = line.split()
            if name in ids:
                labels[np.asarray(idx, dtype=int)] = ids[name]
    finite = np.isfinite(points).all(axis=1)
    return cKDTree(points[finite]), labels[finite]


def views(data, tree, labels, limits):
    times, depths, poses, focal, center = data
    result = []
    for time, depth, extr in zip(times, depths, poses, strict=True):
        view = Camera(extr[:3, 3], extr[:3, :3], focal, center)
        valid = np.isfinite(depth)
        xyz = view.backproject(np.where(valid, depth, 0.))
        roi = valid & ((xyz >= limits[0]) & (xyz <= limits[1])).all(axis=1)
        near = np.full_like(depth, np.inf)
        ids = np.zeros(len(depth), dtype=int)
        distance, nearest = tree.query(xyz[roi])
        ids[roi] = np.where(distance <= .030, labels[nearest], 0)
        # The same crop limits the measured support, updates, and held-out score.
        near[roi] = depth[roi]
        result.append((float(time - times[0]), view, near, ids, int(roi.sum()),
                       int((ids > 0).sum()), float(np.median(distance)) if len(distance) else None))
    return result


def choose(indices, rows, count):
    samples = [int(indices[0])]
    while len(samples) < count:
        distances = np.abs(np.array([row[0] for row in rows])[indices, None]
                           - np.array([rows[i][0] for i in samples]))
        samples.append(int(indices[np.argmax(distances.min(axis=1))]))
    if len(set(samples)) != count:
        raise ValueError('Capture does not support the requested distinct views')
    return samples


def main(root, old_path, new_path, out, input_mib):
    start = perf_counter()
    room, before, after = 'Kitchen', 2, 3
    index = json.loads((root / 'objects/index.json').read_text())
    entries = [{r['obj']: r for r in index if r['room'] == room and r['visit'] == visit and r['plane'] == 0}
               for visit in (before, after)]
    identities = {name: i + 1 for i, name in enumerate(sorted(set(entries[0]) | set(entries[1])))}
    centers = np.array([r['center'] for group in entries for r in group.values()])
    limits = (centers.min(axis=0) - [.19, .20, .065], centers.max(axis=0) + [.18, .18, .16])
    old_rows, new_rows = [views(capture(path, input_mib * 2**20), *annotations(root, visit, identities, room), limits)
                          for path, visit in [(old_path, before), (new_path, after)]]
    eligible = []
    for source in (old_rows, new_rows):
        candidates = np.array([i for i, row in enumerate(source) if row[4] >= 350 and row[5] >= 30
                               and row[6] is not None and row[6] <= .070])
        if len(candidates) < 21:
            raise ValueError(f'Only {len(candidates)} registered tabletop views passed the support checks')
        eligible.append(candidates)
    history_ids = choose(eligible[0], old_rows, 12)
    # Fixed alternating temporal partition. New-frame depth never leaks to fitting.
    fit_ids = choose(eligible[1][::2], new_rows, 5)
    fit_times = np.asarray([new_rows[i][0] for i in fit_ids])
    test_pool = np.array([i for i in eligible[1][1::2]
                          if np.min(np.abs(new_rows[i][0] - fit_times)) >= .40])
    if len(test_pool) < 8:
        raise ValueError('Fewer than eight independent post-rearrangement sensor observations')
    test_ids = choose(test_pool, new_rows, 8)
    points, ids = [], []
    for _, view, depth, label, *_ in [old_rows[i] for i in history_ids]:
        valid = np.isfinite(depth)
        points.append(view.backproject(np.where(valid, depth, 0.))[valid])
        ids.append(label[valid])
    old, labels, *_ = pool(np.concatenate(points), np.concatenate(ids), .007)
    keep = np.ones(len(old), dtype=bool)
    for name, prior in entries[0].items():
        part = labels == identities[name]
        current = entries[1].get(name)
        if current is None:
            keep[part] = False
            continue
        with np.load(root / 'objects' / prior['file']) as a, np.load(root / 'objects' / current['file']) as b:
            transform = b['T'] @ np.linalg.inv(a['T'])
        old[part] = old[part] @ transform[:3, :3].T + transform[:3, 3]
    old = old[keep]
    evaluation = [(row[1], row[2], Projection(row[1], old).render(), np.isfinite(row[2]))
                  for row in [new_rows[i] for i in test_ids]]
    out.mkdir(parents=True, exist_ok=False)
    rows, matched, timing = [], [], []
    for count in (3, 5):
        t = perf_counter()
        arms = score_updates(old, [new_rows[i][1:4] for i in fit_ids[:count]])
        prepare = perf_counter() - t
        for key, (added, drop, insert) in arms.items():
            t = perf_counter()
            result = score_curve(old, added, drop, insert, evaluation)
            meta = dict(scene='Kitchen_2_to_3', frames=count, method=key)
            rows.extend({**meta, **row} for row in result)
            matched.extend({**meta, **row} for row in match_coverage(result))
            timing.append(dict(**meta, shared_prepare_s=prepare, sweep_test_s=perf_counter() - t))
    write_csv(out / 'curves.csv', rows)
    write_csv(out / 'matched.csv', matched)

    def describe(source, selected):
        return [dict(index=int(i), time_s=source[i][0], roi_rays=source[i][4],
                     labeled_rays=source[i][5], annotation_median_m=source[i][6],
                     origin_m=source[i][1].origin.tolist(),
                     optical_axis=source[i][1].axes[:, 2].tolist()) for i in selected]

    report = dict(kind='physical RGB-D, recorded robot TF and annotated 3D association',
                  compressed_prefix_mib=input_mib,
                  old_frames=describe(old_rows, history_ids), update_frames=describe(new_rows, fit_ids),
                  test_frames=describe(new_rows, test_ids), initial_points=len(old), timing=timing,
                  wall_s=perf_counter() - start)
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'old', 'new', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--input-mib', type=int, default=220)
    args = parser.parse_args()
    main(args.root, args.old, args.new, args.output, args.input_mib)
