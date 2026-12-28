"""Point-cloud fusion, rigid registration and held-out raster metrics for ObChange."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sparse_revisit import Camera, Projection


def camera(data, index):
    pose, k = data['poses'][index], data['K']
    return Camera(pose[:3, 3], pose[:3, :3], k.diagonal()[:2], k[:2, 2])


def fuse(data, masks, classes, spacing=.006):
    points, colors, labels = [], [], []
    for i, mask in enumerate(masks):
        depth = data['depth'][i].ravel()
        valid = np.isfinite(depth)
        points.append(camera(data, i).backproject(np.where(valid, depth, 0))[valid])
        colors.append(data['rgb'][i, ::4, ::4].reshape(-1, 3)[valid] / 255.)
        labels.append(mask.ravel()[valid])
    point, color, label = map(np.concatenate, (points, colors, labels))
    cells = np.floor(point / spacing + .5).astype(np.int32)
    unique, inverse, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    means = np.column_stack([np.bincount(inverse, weights=v) / count for v in point.T])
    rgb = np.column_stack([np.bincount(inverse, weights=v) / count for v in color.T])
    votes = np.bincount(classes * inverse + label, minlength=classes * len(unique)).reshape(-1, classes)
    return means, rgb, votes.argmax(1)


def fit_rigid(src, dst):
    a, b = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src-a).T @ (dst-b))
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    r = vt.T @ correction @ u.T
    return r, b - r @ a


def transfer(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def registration(src, src_color, dst, dst_color, colored):
    # Broad initial orientations allow separated visits with no continuous track.
    rotations = np.concatenate([Rotation.create_group('O').as_matrix(),
                                Rotation.from_euler('z', np.arange(15., 360., 15.), degrees=True).as_matrix()])
    a, b = np.median(src, axis=0), np.median(dst, axis=0)
    factor = .040 if colored else 0.
    feature_a, feature_b = factor * src_color, factor * dst_color
    ref = np.column_stack((dst, feature_b))
    tree = cKDTree(ref)

    def pairs(rotation, shift):
        moved = src @ rotation.T + shift
        moved_features = np.column_stack((moved, feature_a))
        distance, closest = tree.query(moved_features)
        return moved_features, distance, closest

    def trimmed(distances, fraction):
        count = max(3, int(len(distances) * fraction))
        selected = np.argpartition(distances, count - 1)[:count]
        return selected

    def refine(rotation, shift, iterations):
        for i in range(iterations):
            moved, distance, closest = pairs(rotation, shift)
            forward = trimmed(distance, .72)
            if i % 2 == 0:
                back_distance, back_match = cKDTree(moved).query(ref)
                backward = trimmed(back_distance, .72)
                left = np.r_[src[forward], src[back_match[backward]]]
                right = np.r_[dst[closest[forward]], dst[backward]]
            else:
                left, right = src[forward], dst[closest[forward]]
            new_r, new_t = fit_rigid(left, right)
            difference = np.linalg.norm(new_t - shift) + .06 * np.linalg.norm(new_r - rotation)
            rotation, shift = new_r, new_t
            if difference < .00006:
                break
        moved, distance, _ = pairs(rotation, shift)
        backward, _ = cKDTree(moved).query(ref)
        metric = np.mean(distance[trimmed(distance, .85)]) + np.mean(backward[trimmed(backward, .85)])
        return metric, rotation, shift

    seeds = [refine(r, b - r @ a, 7) for r in rotations]
    refined = [refine(r, t, 30) for _, r, t in sorted(seeds, key=lambda item: item[0])[:5]]
    _, rotation, shift = min(refined, key=lambda item: item[0])
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, shift
    return matrix


def estimate(source, target, references, names, colored):
    xyz, rgb, labels = source
    dst, dst_rgb, dst_labels = target
    motions = np.repeat(np.eye(4)[None], len(names), axis=0)
    details = {}
    for i, name in enumerate(names[1:], 1):
        a, b = labels == i, dst_labels == i
        if min(a.sum(), b.sum()) >= 25:
            motions[i] = registration(xyz[a], rgb[a], dst[b], dst_rgb[b], colored)
        else:
            motions[i] = np.nan
        if not np.isfinite(references[i]).all():
            continue
        row = dict(source_points=int(a.sum()), target_points=int(b.sum()))
        if np.isfinite(motions[i]).all():
            center = xyz[a].mean(0, keepdims=True)
            row['center_error_mm'] = float(1000 * np.linalg.norm(transfer(center, motions[i]) - transfer(center, references[i])))
            row['rotation_error_deg'] = float(Rotation.from_matrix(motions[i, :3, :3] @ references[i, :3, :3].T).magnitude() * 180 / np.pi)
        details[name] = row
    return motions, details


def move_assets(points, labels, motions):
    matrices = motions[labels]
    keep = np.isfinite(matrices[:, 0, 0])
    matrices = matrices[keep]
    moved = np.einsum('nij,nj->ni', matrices[:, :3, :3], points[keep]) + matrices[:, :3, 3]
    return moved, keep, matrices[:, :3, :3]


def point_raster(points, colors, labels, data, i):
    projection = Projection(camera(data, i), points)
    order = np.argsort(projection.depth, kind='stable')
    pixel, first = np.unique(projection.pixel[order], return_index=True)
    hits = order[first]
    point = projection.point[hits]
    rgb = np.zeros((120 * 160, 3))
    depth, ids = np.full(120 * 160, np.inf), np.zeros(120 * 160, dtype=int)
    depth[pixel], ids[pixel], rgb[pixel] = projection.depth[hits], labels[point], colors[point]
    return rgb.reshape(120, 160, 3), depth.reshape(120, 160), ids.reshape(120, 160)


def score(samples, data, assets):
    intersections = np.zeros(len(assets), dtype=np.int64)
    union = intersections.copy()
    absolute = correct = finite = total = 0
    per_split = {}
    for i, (_, depth, label) in samples:
        real, truth = data['depth'][i], data['truth'][i]
        valid = np.isfinite(real)
        for j, asset in enumerate(assets):
            a, b = label[valid] == asset, truth[valid] == asset
            intersections[j] += (a & b).sum()
            union[j] += (a | b).sum()
        foreground = valid & np.isin(truth, assets)
        predicted = foreground & np.isfinite(depth)
        error = np.abs(depth[predicted] - real[predicted])
        absolute += error.sum()
        correct += (error <= .015).sum()
        finite += predicted.sum()
        total += foreground.sum()
        per_split[str(data['indices'][i])] = dict(hits_15mm=int((error <= .015).sum()), eligible=int(foreground.sum()))
    iou = np.divide(intersections, union, out=np.full(len(union), np.nan), where=union > 0)
    return dict(instance_iou=[float(v) if np.isfinite(v) else None for v in iou], miou=float(np.nanmean(iou)),
                depth_mae_mm=float(1000*absolute/finite) if finite else None,
                depth_hit_15mm=float(correct/total), depth_coverage=float(finite/total), foreground_rays=int(total),
                per_view=per_split)
