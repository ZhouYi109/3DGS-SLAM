"""Surface-supported replacements and pair controls for a bounded E069 region."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass
class Edit:
    rows: np.ndarray
    value: np.ndarray
    children: tuple = ()


def voxel_means(points, step):
    if len(points) == 0:
        return points
    _, indices, counts = np.unique(np.floor(points / step).astype(np.int32), axis=0,
                                    return_inverse=True, return_counts=True)
    return np.stack([np.bincount(indices, weights=c) / counts for c in points.T], axis=1)


def leaf_pair(p, first, second):
    keep, drop = sorted((first, second), key=lambda i: p[i, 10], reverse=True)
    value = p[keep].copy()
    a, b = p[[keep, drop], 10]
    value[10] = 1 - (1 - a) * (1 - b)
    value[11:] = (a * p[keep, 11:] + b * p[drop, 11:]) / max(a + b, 1e-6)
    return Edit(np.array([keep, drop]), value)


def pairs(p, eligible):
    xyz = p[eligible, :3]
    if len(xyz) < 2:
        return []
    distance, neighbor = cKDTree(xyz).query(xyz, k=min(6, len(xyz)))
    used = np.zeros(len(xyz), dtype=bool)
    edits = []
    # A small footprint tends to have little influence on the existing render.
    cost = p[eligible, 10] * np.prod(np.sort(p[eligible, 7:10], axis=1)[:, 1:], axis=1)
    for i in np.argsort(cost, kind='stable'):
        if used[i]:
            continue
        suitable = (neighbor[i] != i) & ~used[neighbor[i]] & (distance[i] < .06)
        if suitable.any():
            j = neighbor[i, np.flatnonzero(suitable)[0]]
            edits.append(leaf_pair(p, eligible[i], eligible[j]))
            used[[i, j]] = True
    return edits


def fit_sheet(p, rows, witness, witness_ids):
    evidence = witness[np.unique(witness_ids[rows])]
    if len(evidence) < 6:
        return None
    center = evidence.mean(0)
    covariance = (evidence - center).T @ (evidence - center) / len(evidence)
    variance, vectors = np.linalg.eigh(covariance)
    if variance[1] < .018**2 or variance[0] > .017**2 or variance[0] > .18 * variance[1]:
        return None
    frame = vectors[:, ::-1].copy()
    frame[:, 2] = np.cross(frame[:, 0], frame[:, 1])
    offsets = (evidence - center) @ frame
    if np.max(np.abs(offsets[:, 2])) > .042:
        return None
    # Bound the projected principal-axis extents by the observed support.
    lo, hi = offsets[:, :2].min(0), offsets[:, :2].max(0)
    tangent = (hi - lo) / 5.0
    if tangent.min() < .009:
        return None
    center += frame[:, :2] @ ((hi + lo) / 2)
    weight = p[rows, 10] * np.prod(np.sort(p[rows, 7:10], axis=1)[:, 1:], axis=1)
    if weight.sum() <= 1e-8:
        return None
    thickness = np.clip(np.sqrt(variance[0]) * .6, .003, .008)
    a = -np.expm1(-weight.sum() / np.prod(tangent))
    q = Rotation.from_matrix(frame).as_quat()[[3, 0, 1, 2]]
    color = np.average(p[rows, 11:], axis=0, weights=weight)
    return np.r_[center, q, tangent, thickness, np.clip(a, .035, .98), color].astype(p.dtype)


def sheet_forest(p, eligible, witness, witness_ids):
    """Return disjoint coarse sheets, each with a hierarchy of finer proposals."""
    def propose(rows, level):
        if len(rows) < 3:
            return ()
        xyz = p[rows, :3]
        axis = np.argmax(np.ptp(xyz, axis=0))
        candidate = fit_sheet(p, rows, witness, witness_ids)
        children = ()
        if level > 0 and len(rows) >= 12 and np.ptp(xyz[:, axis]) > .09:
            order = rows[np.argsort(xyz[:, axis], kind='stable')]
            half = len(order) // 2
            children = propose(order[:half], level - 1) + propose(order[half:], level - 1)
        return children if candidate is None else (Edit(rows, candidate, children),)

    if not len(eligible):
        return []
    cell = np.floor(p[eligible, :3] / .40).astype(np.int32)
    _, labels = np.unique(cell, axis=0, return_inverse=True)
    sorted_rows = eligible[np.argsort(labels, kind='stable')]
    boundaries = np.flatnonzero(np.diff(np.sort(labels))) + 1
    roots = [node for group in np.split(sorted_rows, boundaries) for node in propose(group, 3)]
    return sorted(roots, key=lambda edit: len(edit.rows), reverse=True)


def plane_probes(points):
    """Find local held-out planes and pairs on nearby nonparallel plane supports."""
    tree = cKDTree(points)
    distance, ids = tree.query(points, k=min(16, len(points)))
    local = points[ids]
    delta = local - local.mean(1, keepdims=True)
    eigenvalues, axes = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta / len(ids[0]))
    fit = (distance[:, -1] < .16) & (eigenvalues[:, 1] > .014**2)
    fit &= (eigenvalues[:, 0] < .009**2) & (eigenvalues[:, 0] < .13 * eigenvalues[:, 1])
    xyz, normal = points[fit], axes[fit, :, 0]
    if len(xyz) < 2:
        return xyz, normal, np.empty((0, 2), dtype=int)
    close = cKDTree(xyz).query_pairs(.13, output_type='ndarray')
    i, j = close.T
    d = xyz[i] - xyz[j]
    folded = np.abs(np.einsum('ij,ij->i', normal[i], normal[j])) < .77
    # Require separation along both normals so coincident noisy normals do not qualify.
    folded &= np.abs(np.einsum('ij,ij->i', d, normal[i])) > .012
    folded &= np.abs(np.einsum('ij,ij->i', d, normal[j])) > .012
    return xyz, normal, close[folded]


def footprint(p, points, normals):
    xyz = p[:, :3]
    ids = cKDTree(xyz).query(points, k=min(32, len(xyz)))[1]
    axes = Rotation.from_quat(p[:, [4, 5, 6, 3]]).as_matrix()
    delta = xyz[ids] - points[:, None]
    a = axes[ids]
    scales = p[ids, 7:10]
    whitened = np.einsum('mki,mkij->mkj', delta, a) / scales
    ray = np.einsum('mi,mkij->mkj', normals, a) / scales
    at = (whitened * ray).sum(2) / (ray * ray).sum(2)
    sq = np.square(whitened - at[..., None] * ray).sum(2)
    response = p[ids, 10] * np.exp(-.5 * sq)
    radius = 3 * np.linalg.norm(np.einsum('mi,mkij->mkj', normals, a) * scales, axis=2)
    extent = np.abs((delta * normals[:, None]).sum(2)) + radius
    covered = ((response >= .5) & (extent <= .025)).any(1)
    return covered, extent[:, 0]
