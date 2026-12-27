"""E074: map retention under changes, real cameras with controlled object removals."""
import csv
import json
import struct
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation
from gsplat import rasterization
from marginal import check, exposure, prefix


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device='cuda')


def read(root):
    data = root/'datasets/mid360/E038'
    views = {}
    with (data/'sparse/0/images.bin').open('rb') as f:
        for _ in range(struct.unpack('<Q', f.read(8))[0]):
            _, w, x, y, z, *rest = struct.unpack('<i7di', f.read(64))
            name = bytearray()
            while (b := f.read(1)) != b'\0':
                if not b:
                    raise EOFError
                name.extend(b)
            f.seek(24*struct.unpack('<Q', f.read(8))[0], 1)
            v = np.eye(4)
            v[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
            v[:3, 3] = rest[:3]
            views[name.decode()] = tensor(v)[None]
    k = tensor([[700, 0, 320], [0, 700, 200], [0, 0, 1]])[None]
    a = PlyData.read(root/'FastGS/runs/E038/point_cloud/iteration_30000/point_cloud.ply')['vertex']
    def cols(keys):
        return tensor(np.stack([a[key] for key in keys], 1))
    def fields(key, n):
        return cols([key+'_'+str(i) for i in range(n)])
    colors = torch.cat([fields('f_dc', 3)[:, None], fields('f_rest', 45).view(-1, 3, 15).transpose(1, 2)], 1)
    scene = dict(means=cols('xyz'), quats=torch.nn.functional.normalize(fields('rot', 4), dim=1),
                 scales=fields('scale', 3).exp(), opacities=tensor(a['opacity'].copy()).sigmoid(), colors=colors)
    ids = torch.tensor(np.load(root/'FlashSplat/runs/E053/labels.npy').astype('int64'), device='cuda')
    assert len(ids) == len(colors) == 205635
    train, test = [(data/(s+'.txt')).read_text().splitlines() for s in ('train', 'test')]
    assert len(test) == 166 and not (set(train) & set(test))
    return scene, ids, views, k, train, test, data


def render(scene, view, k, mask=None):
    args = scene if mask is None else {n: v[mask] for n, v in scene.items()}
    rgb, _, meta = rasterization(**args, viewmats=view, Ks=k, width=640, height=400,
                                 packed=False, sh_degree=3, eps2d=.3)
    return (rgb[0].clamp(0, 1)*255).round().byte(), meta


def rays(meta, phase):
    # Expand every tile intersection on a stratified 4x4 pixel grid, no opaque cutoff.
    offset = meta['isect_offsets'].flatten().long()
    ix = meta['flatten_ids'].long()
    count = torch.diff(offset, append=offset.new_tensor([len(ix)]))
    tile = torch.repeat_interleave(torch.arange(len(offset), device=ix.device), count)
    grid = torch.arange(16, device=ix.device)
    u = (tile%40*16)[:, None]+(grid%4)*4+phase%4
    v = (tile//40*16)[:, None]+(grid//4)*4+phase//4
    x, y = meta['means2d'][0, ix].unbind(1)
    dx, dy = u+.5-x[:, None], v+.5-y[:, None]
    a, b, c = [s[:, None] for s in meta['conics'][0, ix].unbind(1)]
    sigma = .5*(a*dx.square()+c*dy.square())+b*dx*dy
    alpha = (meta['opacities'][0, ix, None]*(-sigma).exp()).clamp_max(.999)
    j, h = torch.where((alpha >= 1/255) & (sigma >= 0))
    pixel = v[j, h]*640+u[j, h]
    order = pixel.argsort(stable=True)
    return pixel[order], ix[j[order]], alpha[j[order], h[order]]


def score(scene, ids, views, k, calib, keep):
    methods = ['static', 'independent', 'object', 'risk', 'sample4', 'isolated']
    scores = {name: torch.zeros_like(scene['opacities']) for name in methods}
    trials = torch.rand(4, len(keep), generator=torch.Generator().manual_seed(13)).cuda() < keep
    for t, name in enumerate(calib):
        _, meta = render(scene, views[name], k)
        ray, idx, a = rays(meta, t%16)
        label = ids[idx]
        static = a.square()*prefix(2*torch.log1p(-a), ray).exp()
        independent = a.square()*prefix(torch.log1p(keep[label]*(a.square()-2*a)), ray).exp()
        obj = exposure(a, ray, label, keep)
        # Upper-tail emphasis through second moment of the change in exposure.
        first = exposure(a, ray, label, keep, 1)
        risk = obj+2*(obj-2*first*static.sqrt()+static).clamp_min(0)
        mc = 0.
        for on in trials:
            w = a*on[label]
            mc = mc + w.square()*prefix(2*torch.log1p(-w), ray).exp()/keep[label]/len(trials)
        key = ray*len(keep)+label
        order = key.argsort(stable=True)
        iso = torch.empty_like(a)
        iso[order] = prefix(2*torch.log1p(-a[order]), key[order])
        for method, value in zip(methods, (static, independent, obj, risk, mc, a.square()*iso.exp())):
            scores[method].index_add_(0, idx, value)
        if t%20 == 0:
            print(t, len(a), flush=True)
    return scores


def psnr(err):
    return -10*np.log10(max(err, 1e-12))


@torch.inference_mode()
def main(root, out):
    t0 = perf_counter()
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True, parents=True)
    numerical = check()
    scene, ids, views, k, train, test, data = read(root)
    calib = train[::12]
    keep = torch.full((int(ids.max())+1,), .7, device='cuda')
    keep[:2] = 1.  # lock unlabeled and the dominant catch-all segment
    torch.cuda.synchronize()
    start = perf_counter()
    scores = score(scene, ids, views, k, calib, keep)
    ranks = {n: v.argsort(descending=True, stable=True) for n, v in scores.items()}
    torch.cuda.synchronize()
    scoring = perf_counter()-start
    print('scored', scoring, flush=True)
    torch.save({n:r.cpu() for n,r in ranks.items()}, out/'ranks.pt')
    gen = torch.Generator().manual_seed(1955)
    edit = (torch.rand(8, len(keep), generator=gen).cuda() < keep)
    suv = ids < 257
    rows = []
    t = perf_counter()
    for j, name in enumerate(test):
        original, _ = render(scene, views[name], k)
        truth = tensor(np.array(Image.open(data/'images'/name).convert('RGB')))
        gt = ((truth-original)/255).square().mean().item()
        current = edit[j%8][ids]
        states = [('static', None, original, None)]
        for kind, changed in [('subset', current), ('suv', suv)]:
            if kind == 'suv' and not 355 <= int(name[:6]) <= 525:
                continue
            target, _ = render(scene, views[name], k, changed)
            region = (original.float()-target).abs().amax(2) >= 15
            if int(region.sum()) >= 128:
                states.append((kind, changed, target, region))
        for ratio in (.5, .75):
            for key, rank in ranks.items():
                mask = torch.zeros_like(ids, dtype=torch.bool)
                mask[rank[:int(len(ids)*ratio)]] = True
                for kind, present, target, region in states:
                    pred, _ = render(scene, views[name], k, mask if present is None else mask & present)
                    sq = ((pred.float()-target)/255).square().mean(2)
                    row = dict(image=name, state=kind, ratio=ratio, method=key, n=int(len(ids)*ratio),
                               pixels=sq.numel() if region is None else int(region.sum()),
                               sse=float(sq.sum() if region is None else sq[region].sum()),
                               gt_db=psnr(float(((truth-pred)/255).square().mean())) if region is None else '',
                               full_gt_db=psnr(gt) if region is None else '')
                    rows.append(row)
        if j%25 == 0:
            print('tested', j, flush=True)
    with (out/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info = dict(calib=calib, tests=len(test), max_error=numerical, scoring_s=scoring,
                eval_s=perf_counter()-t, wall_s=perf_counter()-t0, edit_ids=[torch.where(~x)[0].tolist() for x in edit])
    (out/'summary.json').write_text(json.dumps(info, indent=2))
    print('done', info['wall_s'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
