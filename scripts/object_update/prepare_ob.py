"""Read the public TU Wien ObChange surface release, never the raw rosbags."""
import hashlib
import json
import re
import zipfile
from pathlib import Path
import numpy as np


def prepare(path, out):
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'md5').hexdigest() == '76b5f6e899fe30d2d7830507e6d05410'
    z = zipfile.ZipFile(path)
    out.mkdir(exist_ok=True)
    index = []
    skip = []
    for name in sorted(n for n in z.namelist() if n.endswith('_GT.anno')):
        room, scene, _, p, _ = name.split('/')
        lines = z.read(name).decode().splitlines()
        poses = {}
        for row in z.read(name.replace('_GT.anno', '.anno')).decode().splitlines():
            if ':' not in row:
                continue
            obj = row.split()[0]
            poses.setdefault(obj, []).append(np.fromstring(row.split(':')[1], sep=' ').reshape(4,4))
        table = z.read(f'{room}/{scene}/table.txt').decode()
        planes = re.findall(r'plane:\s+x:\s+(\S+)\s+y:\s+(\S+)\s+z:\s+(\S+)\s+d:\s+(\S+)', table)
        plane = np.array(planes[int(p)], dtype=float)
        plane /= np.linalg.norm(plane[:3])
        if plane[2]<0:
            plane *= -1
        header, data = z.read(name.replace('_GT.anno','.pcd')).split(b'DATA binary\n', 1)
        assert b'FIELDS x y z rgb normal_x normal_y normal_z ' in header
        count = int(header.split(b'POINTS ')[1].split()[0])
        assert not any(data[count*32:])
        pts = np.frombuffer(data, '<f4', count=count*8).reshape(-1,8)
        assert len(pts) == int(header.split(b'POINTS ')[1].split()[0])
        color = pts[:,3].copy().view(np.uint32)
        rgb = ((color[:, None] >> np.array([16,8,0])) & 255).astype(np.uint8)
        finite = np.isfinite(pts[:,:3]).all(1)
        for line in lines:
            fields = line.split()
            if not fields or fields[-1].lower() != 'false':
                continue
            obj = fields[0]
            if len(poses.get(obj, [])) != 1 or len(fields) < 102:
                skip.append((room, scene, p, obj, len(fields)-2))
                continue
            idx = np.array(fields[1:-1], dtype=int)
            gt = np.zeros(len(pts), bool)
            gt[idx] = True
            cloud = pts[gt & finite,:3]
            if len(cloud) < 100:
                continue
            lo, hi = np.quantile(cloud,[.005,.995],axis=0)
            # Oracle box as proposal. Never pass point labels to the estimator.
            center = (hi+lo)*.5
            size = (hi-lo)*.5
            local = finite & (np.abs(pts[:,:3]-center)<size+[.26,.26,.14]).all(1)
            file = f'{room}-{scene}-{p}-{obj}.npz'
            np.savez(out/file, xyz=pts[local,:3], rgb=rgb[local], gt=gt[local],
                     normal=pts[local,4:7], T=poses[obj][0], plane=plane, lo=lo, hi=hi)
            index.append(dict(room=room, visit=int(scene[5:]), plane=int(p), obj=obj,
                              file=file, points=len(cloud), center=center.tolist()))
    (out/'index.json').write_text(json.dumps(index, indent=2))
    (out/'excluded.json').write_text(json.dumps(skip))
    print('retained', len(index), 'skipped', len(skip))


if __name__ == '__main__':
    prepare(Path('ObChange.zip'), Path('objects'))
