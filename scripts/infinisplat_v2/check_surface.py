"""Small GPU regression checks for local fitting, association and opacity."""
import numpy as np
import torch

from local_depth import local_field
from merge_fast import gpu
from surface_map import associate
from visibility import opacity, pose_coordinate


def check():
    z = torch.full((4, 48, 80), 5., device="cuda")
    hold = torch.zeros_like(z, dtype=torch.bool)
    hold[:, :, ::5] = True
    dist = z*1.03
    a = local_field(z, torch.ones_like(z), dist, hold)
    dist[hold] = 16.
    torch.testing.assert_close(local_field(z, torch.ones_like(z), dist, hold), a)

    p = gpu([[0., 0., 2., 1., 0., 0., 0., .01, .01, .002, .7, .4, .3, .2]]).repeat(6, 1)
    p[1, 0] = .004
    p[2, 11] = 2.0  # color conflict
    p[3, 3:7] = gpu([.707107, .707107, 0, 0])  # conflicting normal
    src = torch.tensor([0, 1, 2, 3, 4, 0], device=p.device)
    m, idx, n = associate(p, src, torch.zeros_like(src), gpu([1, .9, .8, .8, 0, .8]))
    assert n == 1 and len(m) == 5 and idx[0] == idx[1]
    assert len(idx[1:].unique()) == 5 and idx[5] != idx[0]
    assert 0 < m[idx[0], 0] < .004 and m[idx[0], 7] > .01
    assert torch.isfinite(m).all()
    alpha = gpu([.1, .5, .9])
    torch.testing.assert_close(1-(1-opacity(alpha, .3))*(1-opacity(alpha, .7)), alpha)
    cameras = np.stack([np.eye(4)]*3)
    cameras[:, 0, 3] = [0, 1, 2]
    target = cameras[1].copy()
    target[0, 3] = 1.25
    assert abs(pose_coordinate(cameras, target)-1.25) < 1e-6
    print("Surface checks passed")


if __name__ == "__main__":
    check()
