"""Distil the visible layers of a redundant splat map to training rays only."""
import json
from pathlib import Path
import numpy as np
import torch
from gsplat import rasterization
from bench import DATA, RUN, BASE, WH, clock, path, gpu, splats, read_fast_cameras


def load_rgb(names):
    from infinisplat.pipeline import prepare_images
    # Exact E057 resize, crop and sampling convention.
    groups = np.array_split(names, (len(names)+39)//40)
    return torch.cat([prepare_images([DATA/'images'/n for n in g], WH[0], max_views=50)[0][0]
                      for g in groups]).permute(0,2,3,1).contiguous().cuda()


@torch.no_grad()
def project(in_memory=False):
    out = path('E087')
    plan = json.loads((BASE/'protocol.json').read_text())
    names = plan['keyframes']
    src = RUN/'E069'
    info = json.loads((src/'merge.json').read_text())
    cams = read_fast_cameras(DATA, names)[0]
    views = gpu(np.linalg.inv(cams))
    k = gpu(np.load(BASE/'submap-000/scene.npz')['intrinsics'][0])
    t0 = clock()
    p = torch.load(src/'world.pt', map_location='cuda', weights_only=True)
    ids = torch.load(src/'membership.pt', map_location='cuda', weights_only=True)
    groups = ids.split(info['by_source'])
    assert len(p) == 56890723 and len(groups) == 110 and len(names) == 331
    near = [plan['near_plane']*s for s in info['meters_per_unit']]
    def block(i, count):
        return rasterization(**splats(p[groups[i]]), viewmats=views[3*i:3*i+count],
                    Ks=k[None].expand(count,-1,-1).contiguous(), width=WH[0], height=WH[1],
                    sh_degree=0, eps2d=.01, near_plane=near[i], packed=True, render_mode='RGB+ED')[:2]
    t1 = clock()
    block(0,4)
    start = clock()
    predictions = []
    for i in range(len(groups)):
        count = 3 if i < len(groups)-1 else 4
        assert names[3*i:3*i+count] == plan['submaps'][i]['keys'][:count]
        image, alpha = block(i,count)
        predictions.append(torch.cat([image, alpha],-1))
    pred = torch.cat(predictions)
    stop = clock()
    print('project', pred.shape, pred[::4,::4,::4].reshape(-1,5).quantile(gpu([.05,.5,.95]),0))
    assert torch.isfinite(pred).all()
    photo = load_rgb(names)
    end = clock()
    result = dict(input=len(p), keys=len(names), load_s=t1-t0, warm_s=start-t1,
                  project_s=stop-start, photo_s=end-stop, total_s=end-t0)
    packet = dict(pred=pred.half(), photo=photo.half(), views=views, k=k,
                  names=names, near=[near[min(j//3,len(near)-1)] for j in range(len(names))])
    if in_memory:
        return packet,result
    torch.save({key:v.cpu() if torch.is_tensor(v) else v for key,v in packet.items()},out/'rays.pt')
    result['with_cache_s'] = clock()-t0
    print(result)
    (out/'prepare.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    torch.set_num_threads(2)
    project()
