"""Optional equal-confidence KL moment matching after frustum ownership."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from gsplat.cuda._wrapper import quat_scale_to_covar_preci
from scipy.spatial.transform import Rotation

from eval_world import evaluate
from merge_fast import gpu, save


def bucket(xyz, target):
    lo, hi, edge = 0., None, .1
    for _ in range(24):
        grid = (xyz/edge).round().long()
        grid -= grid.amin(0)
        _, ny, nz = (grid.amax(0)+1).tolist()
        assert int(grid[:, 0].max())*ny*nz+ny*nz < 2**63
        key = (grid[:, 0]*ny + grid[:, 1])*nz + grid[:, 2]
        bins, ids, counts = torch.unique(key, return_inverse=True, return_counts=True)
        print(edge, len(bins), flush=True)
        if .9*target <= len(bins) <= target:
            return edge, ids, counts
        if len(bins) > target:
            lo = edge
        else:
            hi = edge
        edge = 2*lo if hi is None else (lo+hi)/2
    raise ValueError("Target not reached")


def compress(p, target):
    edge, ids, counts = bucket(p[:, :3], target)
    n = len(counts)
    avg = p.new_zeros(n, 7)
    covs = p.new_zeros(n, 3, 3)
    batches = list(zip(p.split(500000), ids.split(500000), strict=True))
    for block, idx in batches:
        avg.index_add_(0, idx, torch.cat([block[:, :3], block[:, 10:]], 1))
    avg /= counts[:, None]
    for block, idx in batches:
        cov, _ = quat_scale_to_covar_preci(block[:, 3:7].contiguous(),
                                           block[:, 7:10].contiguous(), compute_preci=False)
        delta = (block[:, :3] - avg[idx, :3]).unsqueeze(-1)
        covs.index_add_(0, idx, cov + delta @ delta.transpose(1, 2))
    covs /= counts[:, None, None]
    covs += 1e-6*torch.eye(3, device=p.device)
    values, vectors = np.linalg.eigh(covs.cpu().numpy())
    vectors[np.linalg.det(vectors) < 0, :, 0] *= -1
    q = Rotation.from_matrix(vectors).as_quat()[:, [3, 0, 1, 2]]
    scales = np.sqrt(np.maximum(values, 1e-6))
    result = torch.cat([avg[:, :3], gpu(q), gpu(scales), avg[:, 3:]], 1)
    assert torch.isfinite(result).all()
    return result, edge


@torch.inference_mode()
def main(data, base, source, out):
    start = perf_counter()
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((source/"merge.json").read_text())
    plan = json.loads((base/"protocol.json").read_text())
    wh = json.loads((base/"summary.json").read_text())["processed_wh"]
    original = torch.load(source/"world.pt", map_location="cuda", weights_only=True)
    p, edge = compress(original, 2000000)
    torch.cuda.synchronize()
    info.update(voxel_s=perf_counter()-start, voxel_m=edge, before_voxel=len(original),
                gaussians=len(p))
    torch.save(p.cpu(), out/"world.pt")
    info["voxel_with_save_s"] = perf_counter()-start
    save(out/"merge.json", info)
    evaluate(data, base, out, p, info, plan, wh, start)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
