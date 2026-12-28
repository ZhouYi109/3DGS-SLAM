"""Adapt SAGA's scale-gated affinity training to the fixed ObChange instance masks.

Reference: Jumpat/SegAnyGAussians at 2d4c5d77c857c956d747e4775d3d72c4ec5dfe16.
The prompted masks are disjoint, so the target affinity is scale-independent.
"""

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.preprocessing import QuantileTransformer
from torch import nn
from torch.nn.functional import normalize

from ob_rigid_baselines import camera
from run_ob_baselines import gpu, render


def supervision(data, masks, classes):
    labeled = []
    for i, mask in enumerate(masks):
        depth = data['depth'][i].ravel()
        valid = np.isfinite(depth)
        xyz = camera(data, i).backproject(np.where(valid, depth, 0))
        per_image = {}
        for label in range(classes):
            ids = np.flatnonzero(valid & (mask.ravel() == label))
            if len(ids) >= 12:
                per_image[label] = (ids, 2.*np.linalg.norm(xyz[ids].std(axis=0)))
        labeled.append(per_image)
    scales = np.array([scale for row in labeled for _, scale in row.values()]).reshape(-1, 1)
    transform = QuantileTransformer(n_quantiles=min(len(scales), 128), output_distribution='uniform').fit(scales)
    return labeled, transform


def fit_saga(cloud, data, masks, classes, steps):
    """Fit affinity features and query them with the same training mask prompts."""
    torch.manual_seed(260)
    rng = np.random.default_rng(260)
    labeled, transform = supervision(data, masks, classes)
    neighbors = gpu(cKDTree(cloud['means'].cpu().numpy()).query(cloud['means'].cpu().numpy(), k=16)[1], torch.long)
    codes = nn.Parameter(.01 * torch.randn(len(neighbors), 32, device='cuda'))
    gate = nn.Sequential(nn.Linear(1, 32, device='cuda'), nn.Sigmoid())
    opt = torch.optim.Adam([codes, *gate.parameters()], lr=.0025)
    losses = []
    eligible = [i for i, row in enumerate(labeled) if len(row) > 1]
    if not eligible:
        raise ValueError('No foreground mask with enough measured depth for contrastive supervision')
    for step in range(steps):
        if step % len(eligible) == 0:
            order = rng.permutation(eligible)
        i = order[step % len(eligible)]
        row = labeled[i]
        chosen = [rng.choice(ids, min(len(ids), 72), replace=False) for ids, _ in row.values()]
        anchors = gpu(np.concatenate(chosen), torch.long)
        labels = gpu(np.repeat(list(row), [len(ids) for ids in chosen]), torch.long)
        area = gpu(np.repeat([len(ids) for ids, _ in row.values()], [len(ids) for ids in chosen]))
        weight = 1. / (area[:, None] * area[None, :])
        weight = 1. + 9. * (weight - weight.min()) / (weight.max() - weight.min()).clamp_min(1e-12)
        same = labels[:, None] == labels[None, :]
        triangle = torch.triu(torch.ones_like(same), diagonal=1)
        scales = np.sort([0.] + [size for _, size in row.values()])
        scales = rng.uniform(scales[:-1], scales[1:])
        scale_gates = gate(gpu(transform.transform(scales[:, None])))
        opt.zero_grad(set_to_none=True)
        feat = normalize(codes[neighbors].mean(1), dim=1)
        image, alpha = render(cloud, data, i, colors=feat)
        pixels = image[..., :-1].reshape(-1, codes.shape[1])[anchors]
        conditioned = normalize(scale_gates[:, None] * pixels[None], dim=2)
        affinity = conditioned @ conditioned.transpose(1, 2)
        good = triangle & same & (affinity.detach() < .75).any(0)
        bad = triangle & ~same & (affinity.detach() > .50).any(0)
        positive = -(weight[good][None] * affinity[:, good]).sum() / (len(scales)*good.sum()).clamp_min(1)
        negative = (weight[bad][None] * affinity[:, bad].relu()).sum() / (len(scales)*bad.sum()).clamp_min(1)
        visible = alpha > .5
        norm_loss = (1.-image[..., :-1][visible].norm(dim=1).mean())**2
        loss = positive + negative + norm_loss
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps-1:
            losses.append(float(loss.detach()))

    with torch.no_grad():
        feat = normalize(codes[neighbors].mean(1), dim=1)
        images = [render(cloud, data, i, colors=feat)[0][..., :-1].reshape(-1, codes.shape[1]) for i in range(len(masks))]
        scores = torch.full((len(feat), classes), -.01, device='cuda')
        scores[:, 0] = .75
        for label in range(1, classes):
            observations = [(i, ids, scale) for i, row in enumerate(labeled) if label in row for ids, scale in [row[label]]]
            if not observations:
                continue
            scale = np.median([scale for _, _, scale in observations])
            channel_weights = gate(gpu(transform.transform([[scale]])))[0]
            samples = []
            for i, ids, _ in observations:
                inside = cv2.erode((masks[i] == label).astype('u1'), np.ones((3, 3), 'u1')).ravel()[ids] > 0
                if inside.sum() >= 8:
                    ids = ids[inside]
                proxy = normalize(images[i][ids] * channel_weights, dim=1)
                samples.append(normalize(proxy.mean(0), dim=0))
            query = normalize(torch.stack(samples).mean(0), dim=0)
            scores[:, label] = normalize(feat * channel_weights, dim=1) @ query
        predicted = scores.argmax(1).cpu().numpy()
    return predicted, dict(loss_samples=losses, foreground_counts=np.bincount(predicted, minlength=classes).tolist(),
                           query_threshold=.75, features=32, knn=16)
