"""Extract a frozen ObChange RGB-D split for segmentation and rigid transfer."""

import argparse
import json
import struct
from pathlib import Path
from time import perf_counter

import numpy as np

from sparse_revisit_obchange import annotations, capture, choose, decompress_member, header, records, string, views


def synchronized_rgb(path, max_bytes, requested):
    conns = {}
    distance = np.full(len(requested), np.inf)
    images = np.empty((len(requested), 480, 640, 3), np.uint8)
    for bag_msg, chunk in records(decompress_member(path, max_bytes)):
        if bag_msg[b'op'] != b'\x05':
            continue
        for msg, payload in records([chunk]):
            op = msg[b'op']
            if op == b'\x07':
                conns[msg[b'conn']] = msg[b'topic']
            if op != b'\x02' or not conns[msg[b'conn']].endswith(b'/rgb/image_raw'):
                continue
            time, _, i = header(payload, 0)
            delta = np.abs(time - requested)
            better = (delta < distance) & (delta < .08)
            if not better.any():
                continue
            shape = struct.unpack_from('<II', payload, i)
            encoding, j = string(payload, i + 8)
            step, size = struct.unpack_from('<II', payload, j + 1)
            if shape != (480, 640) or encoding not in ('rgb8', 'bgr8') or step < 1920 or size != 480 * step:
                raise ValueError(f'Unsupported RGB layout {shape}, {encoding}, {step}')
            rgb = np.frombuffer(payload, np.uint8, count=size, offset=j + 9).reshape(480, step)
            rgb = rgb[:, :1920].reshape(480, 640, 3)
            images[better] = rgb if encoding == 'rgb8' else rgb[..., ::-1]
            distance[better] = delta[better]
    if not np.isfinite(distance).all():
        raise ValueError('Missing synchronized RGB')
    return images, distance


def boxes_for(labels, class_count):
    boxes = np.full((len(labels), class_count, 4), -1, dtype=np.int16)
    for i, image in enumerate(labels.reshape(-1, 120, 160)):
        for j in range(1, class_count + 1):
            y, x = np.nonzero(image == j)
            if len(x) >= 12:
                boxes[i, j - 1] = np.clip([4*x.min()-7, 4*y.min()-7, 4*x.max()+7, 4*y.max()+7],
                                          [0, 0, 0, 0], [639, 479, 639, 479])
    return boxes


def prepare(root, reference, output):
    start = perf_counter()
    protocol = json.loads(reference.read_text(encoding='utf-8'))
    index = json.loads((root / 'objects/index.json').read_text(encoding='utf-8'))
    entries = [{r['obj']: r for r in index if r['room'] == 'Kitchen' and r['visit'] == visit and r['plane'] == 0}
               for visit in (2, 3)]
    names = sorted(entries[0].keys() | entries[1].keys())
    identities = {name: i + 1 for i, name in enumerate(names)}
    centers = np.array([r['center'] for group in entries for r in group.values()])
    limits = (centers.min(axis=0) - [.19, .20, .065], centers.max(axis=0) + [.18, .18, .16])
    transforms = np.full((len(names) + 1, 4, 4), np.nan)
    transforms[0] = np.eye(4)
    for name in entries[0].keys() & entries[1].keys():
        with np.load(root / 'objects' / entries[0][name]['file']) as before:
            with np.load(root / 'objects' / entries[1][name]['file']) as after:
                transforms[identities[name]] = after['T'] @ np.linalg.inv(before['T'])
    max_bytes = protocol['compressed_prefix_mib'] * 2**20
    output.mkdir(parents=True, exist_ok=False)
    timings = {}
    for visit, fit_key, test_key in ((2, 'old_frames', None), (3, 'update_frames', 'test_frames')):
        path = root / 'obchange-raw' / f'kitchen-{visit}.member'
        raw = capture(path, max_bytes)
        rows = views(raw, *annotations(root, visit, identities, 'Kitchen'), limits)
        fit = [f['index'] for f in protocol[fit_key]]
        if test_key:
            test = [f['index'] for f in protocol[test_key]]
        else:
            candidates = np.array([i for i, row in enumerate(rows) if row[4] >= 350 and row[5] >= 30
                                   and row[6] is not None and row[6] <= .070
                                   and min(abs(row[0] - rows[j][0]) for j in fit) >= .40])
            test = choose(candidates, rows, 8)
        assert set(fit).isdisjoint(test)
        selected = fit + test
        times, _, poses, focal, center = raw
        rgb, lag = synchronized_rgb(path, max_bytes, times[selected])
        depth = np.stack([rows[i][2].reshape(120, 160) for i in selected]).astype(np.float32)
        labels = np.stack([rows[i][3].reshape(120, 160) for i in selected]).astype(np.uint8)
        np.savez_compressed(output / f'visit{visit}.npz', rgb=rgb, depth=depth,
                            truth=labels, fit=len(fit), boxes=boxes_for(labels[:len(fit)], len(names)),
                            poses=poses[selected], K=[[focal[0], 0, center[0]], [0, focal[1], center[1]], [0, 0, 1]],
                            indices=selected, times=times[selected], sync_s=lag)
        timings[f'visit{visit}_through_s'] = perf_counter() - start
    np.save(output / 'transforms.npy', transforms)
    (output / 'protocol.json').write_text(json.dumps(dict(names=['background'] + names, times=timings,
                                                         source='E258', prefix_mib=protocol['compressed_prefix_mib']),
                                                   indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.reference, args.output)
