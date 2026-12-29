"""Fixed-topology MID360 pilot for free-space and measured-hit supervision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
from pathlib import Path
from time import perf_counter
import weakref

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from score_mid360_lidar import read_split, write_json
from score_tum_rgbd import PlyData, load_cloud, rasterization, tensor
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


MODES = ("base", "free", "window")
SUPPORT = 5.
NEAR = .5
MOVE = .10
LOG_SCALE = .15
LOGIT = .50


def read_rays(path):
    with np.load(path) as record:
        origin, endpoint = record["origin"], record["endpoint"]
    vector = endpoint-origin
    length = np.linalg.norm(vector, axis=1)
    if np.any((length <= NEAR) | (length >= 60.) | ~np.isfinite(length)):
        raise ValueError(f"Invalid verified beam in {path}")
    return np.column_stack((origin, vector/length[:, None], length))


def tolerance(ranges):
    return np.maximum(.05, .01*ranges)


class CandidateBoxes:
    def __init__(self, library, xyz, rotation, scale, motion=0., scale_growth=1., alternative=None):
        self.library = ctypes.CDLL(str(library.resolve()))
        search = self.library.native_ray_candidates
        matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
        search.argtypes = [ctypes.c_void_p, matrix, ctypes.c_int,
                           ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int)]
        search.restype = None
        self.search = search
        create = self.library.make_native_candidate_tree
        create.argtypes = [matrix, ctypes.c_int]
        create.restype = ctypes.c_void_p
        release = self.library.release_native_candidate_tree
        release.argtypes = [ctypes.c_void_p]
        release.restype = None
        extent = motion + SUPPORT * np.linalg.norm(rotation * (scale[:, None, :]*scale_growth), axis=2)
        lo, hi = xyz-extent, xyz+extent
        if alternative is not None:
            other_xyz, other_rotation, other_scale = alternative
            other_extent = SUPPORT * np.linalg.norm(other_rotation*other_scale[:, None, :], axis=2)
            lo, hi = np.minimum(lo, other_xyz-other_extent), np.maximum(hi, other_xyz+other_extent)
        self.bounds = np.column_stack((lo, hi))
        if not len(self.bounds) or not np.isfinite(self.bounds).all():
            raise ValueError("Invalid Gaussian candidate bounds")
        self.index = create(self.bounds, len(self.bounds))
        # The C++ tree borrows the box storage for its lifetime.
        self.cleanup = weakref.finalize(self, self._release, release, self.index, self.bounds)

    @staticmethod
    def _release(release, index, _bounds):
        release(index)

    def pairs(self, beams):
        queries = np.ascontiguousarray(beams.copy(), dtype=np.float64)
        queries[:, 6] += tolerance(queries[:, 6])
        offsets = np.empty(len(beams)+1, dtype=np.int64)
        pointer = offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        self.search(self.index, queries, len(queries), pointer, None)
        ids = np.empty(offsets[-1], dtype=np.int32)
        if len(ids):
            self.search(self.index, queries, len(queries), pointer, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        ray_ids = np.repeat(np.arange(len(beams), dtype=np.int32), np.diff(offsets))
        return np.column_stack((ray_ids, ids))


def pair_optical_thickness(beam, pair, center, scale, rotation, opacity):
    """Integrate each compact Gaussian before and within the measured interval."""
    ids, gaussians = pair.T
    origin, direction, depth = beam[ids, :3], beam[ids, 3:6], beam[ids, 6]
    local = rotation[gaussians].transpose(1, 2)
    inverse_scale = scale[gaussians].reciprocal()
    p = torch.bmm(local, (origin-center[gaussians]).unsqueeze(-1)).squeeze(-1)*inverse_scale
    v = torch.bmm(local, direction.unsqueeze(-1)).squeeze(-1)*inverse_scale
    sigma = v.square().sum(1).rsqrt()
    t = -(p*v).sum(1)*sigma.square()
    radial = (p+t[:, None]*v).square().sum(1)
    support = (SUPPORT**2-radial).clamp_min(1e-10).sqrt()
    valid = radial < SUPPORT**2
    response = (opacity[gaussians]*torch.exp(-.5*radial)).clamp_max(.999)
    amplitude = -torch.log1p(-response)*valid
    margin = torch.maximum(depth.new_full((), .05), .01*depth)

    def cdf(s):
        coordinate = (s-t)/sigma
        clipped = torch.minimum(torch.maximum(coordinate, -support), support)
        return .5*torch.erf(clipped/math.sqrt(2.))

    lo, hi, start = cdf(depth-margin), cdf(depth+margin), cdf(NEAR)
    return amplitude[:, None]*torch.stack((lo-start, hi-lo), dim=1)


def optical_thickness(beam, pair, center, scale, rotation, opacity):
    contributions = pair_optical_thickness(beam, pair, center, scale, rotation, opacity)
    return torch.zeros((len(beam), 2), device=beam.device, dtype=beam.dtype).index_add(
        0, pair[:, 0], contributions)


def project_targets(packet, height, width, stride):
    points = np.fromfile(packet, "<f4", offset=68).reshape(-1, 9)
    uv = points[:, 6:8].astype(np.intp)
    coords = uv // stride
    flat = coords[:, 0] + width*coords[:, 1]
    if np.any((coords < 0) | (coords >= [width, height])):
        raise ValueError(f"Pixel out of bounds in {packet}")
    # Same nearest-block-center selection as the native two-resolution target.
    rank = np.square(uv % stride - (stride-1)/2).sum(1)
    order = np.argsort(rank, kind="stable")
    chosen = order[np.unique(flat[order], return_index=True)[1]]
    target = np.zeros((height, width), dtype=np.float32)
    target.flat[flat[chosen]] = points[chosen, 8]
    return target


def load_camera(data, packets, names, stride):
    sparse = data / "sparse/0"
    intr, = read_intrinsics_binary(str(sparse / "cameras.bin")).values()
    poses = {p.name: p for p in read_extrinsics_binary(str(sparse / "images_fast.bin")).values()}
    height, width = intr.height // stride, intr.width // stride
    fx, fy, cx, cy = np.asarray(intr.params)/stride
    ks = tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    views = np.broadcast_to(np.eye(4), (len(names), 4, 4)).copy()
    for i, name in enumerate(names):
        pose = poses[name]
        views[i, :3, :3], views[i, :3, 3] = qvec2rotmat(pose.qvec), pose.tvec

    def load(name):
        with Image.open(packets / "images" / name) as im:
            rgb = np.asarray(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
        depth = project_targets(packets / "training_packets" / (name + ".bin"), height, width, stride)
        return rgb, depth

    with ThreadPoolExecutor(max_workers=6) as workers:
        rgb, depth = zip(*workers.map(load, names), strict=True)
    return (torch.from_numpy(np.stack(rgb)).cuda(), tensor(np.stack(depth)),
            tensor(views), ks, height, width)


def matrix_from_scene(scene):
    q = scene["quats"].detach().cpu().numpy()[:, [1, 2, 3, 0]]
    return Rotation.from_quat(q).as_matrix()


def train(args):
    torch.set_num_threads(2)
    started = perf_counter()
    train_names, test_names = read_split(args.packets)
    if (len(train_names), len(test_names)) != (1157, 166):
        raise ValueError("Expected the frozen MID360 split")
    names = train_names
    rng = np.random.default_rng(298)
    order = rng.permutation(len(names))
    groups = [order[i:i+args.batch] for i in range(0, len(order), args.batch)]
    if args.steps is not None:
        groups = groups[:args.steps]
    if not groups:
        raise ValueError("No frames for refinement")
    frames_used = len(np.concatenate(groups))
    scene, degree = load_cloud(args.model)
    scene = {key: value.detach().contiguous() for key, value in scene.items()}
    rotation = matrix_from_scene(scene)
    boxes = CandidateBoxes(args.library, scene["means"].cpu().numpy(), rotation,
                           scene["scales"].cpu().numpy(), MOVE, math.exp(LOG_SCALE))
    rotation = tensor(rotation)
    rgb, depth, views, k, height, width = load_camera(args.cameras, args.packets, names, stride=2)
    cached = []
    for rows in groups:
        rays = []
        for i in rows:
            beam = read_rays(args.rays / (names[i]+".npz"))
            selected = rng.choice(len(beam), min(args.rays_per_frame, len(beam)), replace=False)
            rays.append(beam[selected])
        bundle = np.concatenate(rays)
        cached.append((tensor(bundle), torch.from_numpy(boxes.pairs(bundle)).cuda()))
    torch.cuda.synchronize()
    shared_s = perf_counter()-started
    raw = PlyData.read(args.model)["vertex"].data
    initial = (scene["means"], tensor(np.column_stack([raw[f"scale_{i}"] for i in range(3)])),
               tensor(raw["opacity"].copy()))
    counters = dict(train_frames=frames_used, steps=len(groups),
                    lidar_samples=sum(len(r) for r, _ in cached),
                    candidate_pairs=sum(len(p) for _, p in cached),
                    peak_batch_pairs=max(len(p) for _, p in cached), prepare_shared_s=shared_s)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", dict(**counters, test_frames=len(test_names),
               frames=[names[i] for rows in groups for i in rows], ray_weight=args.weight,
               move_m_per_axis=MOVE, log_scale_change=LOG_SCALE, logit_change=LOGIT,
               ray_range_tolerance={"floor_m": .05, "relative": .01}, extent_sigma=SUPPORT))
    print(counters, flush=True)
    for mode in MODES:
        began = perf_counter()
        center, log_scale, logit = params = tuple(torch.nn.Parameter(x.clone()) for x in initial)
        opt = torch.optim.Adam([dict(params=[center], lr=.001),
                                dict(params=[log_scale, logit], lr=.002)], fused=True)
        bounds = [(x-limit, x+limit) for x, limit in zip(initial, (MOVE, LOG_SCALE, LOGIT), strict=True)]
        stats = center.new_zeros(5)
        train_start = perf_counter()
        for rows, (beam, pair) in zip(groups, cached, strict=True):
            opt.zero_grad(set_to_none=True)
            scale, opacity = log_scale.exp(), logit.sigmoid()
            rendered, alpha, _ = rasterization(
                means=center, quats=scene["quats"], scales=scale, opacities=opacity,
                colors=scene["colors"], viewmats=views[rows], Ks=k.expand(len(rows), -1, -1).contiguous(),
                width=width, height=height, sh_degree=degree, packed=True, render_mode="RGB+ED",
                near_plane=.2, eps2d=.3,
            )
            photometric = F.l1_loss(rendered[..., :3], rgb[rows].float()/255.)
            target = depth[rows]
            valid = (target > 0) & (alpha[..., 0].detach() >= .5)
            metric = F.smooth_l1_loss(rendered[..., 3], target, beta=.03, reduction="none")
            metric = (metric*valid).sum()/valid.sum().clamp_min(1)
            loss = photometric + .25*metric
            prefix = hit = center.new_zeros(())
            if mode != "base":
                u, v = optical_thickness(beam, pair, center, scale, rotation, opacity).T
                prefix = u.mean()
                loss = loss + args.weight*prefix
                if mode == "window":
                    hit = -torch.log(-torch.expm1(-v) + 1e-6).mean()
                    loss = loss + args.weight*hit
            loss.backward()
            opt.step()
            with torch.no_grad():
                for value, (lo, hi) in zip(params, bounds, strict=True):
                    value.clamp_(lo, hi)
                stats += torch.stack((photometric, metric, prefix, hit, valid.sum()))
        torch.cuda.synchronize()
        train_s = perf_counter()-train_start
        output = args.output / mode
        output.mkdir()
        ply = PlyData.read(args.model)
        vertex = ply["vertex"].data
        for fields, value in zip(("xyz", ("scale_0", "scale_1", "scale_2"), ("opacity",)),
                                 params, strict=True):
            values = value.detach().reshape(len(center), -1).cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite trained parameters in {mode}")
            for field, column in zip(fields, values.T, strict=True):
                vertex[field] = column
        ply.write(output / "map.ply")
        report = dict(mode=mode, gaussians=len(center), train_s=train_s, branch_wall_s=perf_counter()-began,
                      mean_train_step=dict(zip(("rgb", "camera_depth", "prefix", "hit", "valid_camera_samples"),
                                               (stats / len(groups)).tolist(), strict=True)))
        write_json(output / "train.json", report)
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cameras", "packets", "rays", "model", "library", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--weight", type=float, default=.02)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--rays-per-frame", type=int, default=192)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    train(args)
