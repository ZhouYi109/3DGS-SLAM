"""Add RGB-D supervision to the native InstantGS training update on TUM or MID360."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

from gsplat import rasterization
import numpy as np
import torch
from torch.nn import functional as F

import instantgs
from predict_tum_spnet import sparse_depth
from train_instant_surface import main as train_surface
from utils import system_utils
from utils.colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


def reduce_targets(measured, predicted, height, width):
    """Prefer a real sample nearest each low-resolution pixel center, then a prediction."""
    step_y, step_x = measured.shape[0] // height, measured.shape[1] // width
    if measured.shape != (height * step_y, width * step_x):
        raise ValueError("Expected integer InstantGS resolution levels")
    center = ((step_y - 1) / 2, (step_x - 1) / 2)
    offsets = sorted(np.ndindex(step_y, step_x), key=lambda p: sum((a - b) ** 2 for a, b in zip(p, center)))
    output = np.zeros((height, width), dtype=np.float32)
    for y, x in offsets:
        samples = measured[y::step_y, x::step_x]
        np.copyto(output, samples, where=output == 0)
    observed = output > 0
    count = int(observed.sum())
    if predicted is not None:
        y, x = offsets[0]
        np.copyto(output, predicted[y::step_y, x::step_x], where=output == 0)
    return output, observed, (count, int(np.count_nonzero(output)) - count)


class DepthGradient:
    def __init__(self, args, batches, cameras):
        started = perf_counter()
        data = args.training_depth
        train = (data / "train.txt").read_text().splitlines()
        test = (data / "test.txt").read_text().splitlines()
        if ((len(train), len(test)) not in {(499, 72), (1157, 166)}
                or len(set(train + test)) != len(train) + len(test)):
            raise ValueError("Expected a frozen TUM or MID360 split")
        if args.completion is not None:
            entries = json.loads((args.completion / "summary.json").read_text())["frames"]
            if [row["frame"] for row in entries] != train:
                raise ValueError("SPNet predictions do not match the fixed training frames")

        intr, = read_intrinsics_binary(str(data / "sparse/0/cameras.bin")).values()
        poses = {p.name: p for p in read_extrinsics_binary(str(data / "sparse/0/images.bin")).values()}
        sizes = sorted({cam.resolution_key for cam in cameras})
        camera_rows = [(cam.image_name + ".png", cam.resolution_key) for cam in cameras]
        if {name for name, _ in camera_rows} != set(train) or sorted(poses)[::8] != test:
            raise ValueError("Native cameras do not match the frozen split")
        train_ids = {name: i for i, name in enumerate(train)}
        near, far = json.loads((data / "protocol.json").read_text())["depth_range"]
        shape = (intr.height, intr.width)

        def load_frame(name):
            real = sparse_depth(data / "training_packets" / f"{name}.bin", shape)
            pred = None
            if args.completion is not None:
                pred = np.fromfile(args.completion / f"{train_ids[name]:04d}.f32", dtype="<f4").reshape(shape)
                pred[(~np.isfinite(pred)) | (pred < near) | (pred > far)] = 0
            return [reduce_targets(real, pred, *size) for size in sizes]

        targets = [np.empty((len(train), *size), dtype=np.float32) for size in sizes]
        observed = [np.empty((len(train), *size), dtype=bool) for size in sizes] if args.completion else None
        counts = np.zeros((len(sizes), len(train), 2), dtype=np.int64)
        with ThreadPoolExecutor(max_workers=4) as workers:
            for row, values in enumerate(workers.map(load_frame, train)):
                for level, (target, measured_mask, count) in enumerate(values):
                    targets[level][row] = target
                    if observed is not None:
                        observed[level][row] = measured_mask
                    counts[level, row] = count
        targets = [torch.from_numpy(level).cuda() for level in targets]
        self.observed = [torch.from_numpy(level).cuda() for level in observed] if observed is not None else None
        views = np.broadcast_to(np.eye(4, dtype=np.float32), (len(train), 4, 4)).copy()
        for row, name in enumerate(train):
            views[row, :3, :3] = qvec2rotmat(poses[name].qvec)
            views[row, :3, 3] = poses[name].tvec
        views = torch.from_numpy(views).cuda()
        fx, fy, cx, cy = intr.params

        self.batches = {}
        visits = np.zeros(len(sizes), dtype=np.int64)
        sampled = np.zeros((len(sizes), 2), dtype=np.int64)
        for iteration, selected in batches:
            names, shapes = zip(*(camera_rows[i] for i in selected), strict=True)
            height, width = shapes[0]
            if any(size != shapes[0] for size in shapes):
                raise ValueError("Depth batch has mixed image sizes")
            level = sizes.index(shapes[0])
            rows = [train_ids[name] for name in names]
            visits[level] += len(rows)
            sampled[level] += counts[level, rows].sum(axis=0)
            sx, sy = width / intr.width, height / intr.height
            k = views.new_tensor([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]])
            self.batches[iteration] = (targets[level], torch.tensor(rows, device="cuda"), views[rows],
                                       k.expand(len(rows), -1, -1).contiguous(), height, width, level)
        self.weight = args.depth_weight
        self.completion_weight = args.completion_weight
        self.levels = [dict(height=h, width=w, camera_visits=int(visits[i]),
                            measured_samples=int(sampled[i, 0]), completed_samples=int(sampled[i, 1]))
                       for i, (h, w) in enumerate(sizes)]
        self.stats = views.new_zeros((len(sizes), 4), dtype=torch.float64)
        self.calls = set()
        torch.cuda.synchronize()
        self.load_s = perf_counter() - started

    @torch.enable_grad()
    def __call__(self, iteration, xyz, scale, rotation, opacity):
        targets, rows, views, k, height, width, level = self.batches[iteration]
        params = tuple(value.detach().requires_grad_() for value in (xyz, scale, rotation, opacity))
        center, log_scale, quat, logit = params
        depth, alpha, _ = rasterization(
            means=center, quats=F.normalize(quat, dim=-1), scales=log_scale.exp(),
            opacities=logit.sigmoid().flatten(), colors=center.new_zeros((len(center), 1)), viewmats=views, Ks=k,
            height=height, width=width, packed=True, render_mode="ED", eps2d=.3, near_plane=.2,
        )
        target = targets.index_select(0, rows)
        valid = (target > 0) & (alpha[..., 0].detach() >= .5)
        error = F.smooth_l1_loss(depth[..., 0], target, beta=.03, reduction="none")
        support = valid.sum()
        measured_support = support
        if self.observed is None:
            loss = (error * valid).sum() / support.clamp_min(1)
        else:
            observed = self.observed[level].index_select(0, rows)
            measured = valid & observed
            measured_support = measured.sum()
            if self.completion_weight is None:
                loss = (error * valid).sum() / support.clamp_min(1)
            else:
                completed = valid & ~observed
                measured_loss = (error * measured).sum() / measured_support.clamp_min(1)
                completed_loss = (error * completed).sum() / (support - measured_support).clamp_min(1)
                loss = measured_loss + (self.completion_weight / self.weight) * completed_loss
        # InstantGS's packed RGB backward sums per-view means across the batch.
        grads = torch.autograd.grad(loss * (self.weight * len(rows)), params)
        gradient = torch.cat([grad.detach().reshape(len(center), -1) for grad in grads], dim=1)
        if iteration not in self.calls:
            self.calls.add(iteration)
            self.stats[level, 0] += support.detach()
            self.stats[level, 1] += loss.detach()
            self.stats[level, 2] += 1
            self.stats[level, 3] += measured_support.detach()
        return gradient

    def report(self, path):
        if self.calls != self.batches.keys():
            raise RuntimeError("Missing depth supervision in the native training loop")
        for level, (support, loss, steps, measured) in zip(self.levels, self.stats.tolist(), strict=True):
            level.update(contributing_samples=int(support), contributing_measured_samples=int(measured),
                         contributing_completed_samples=int(support - measured), mean_depth_loss=loss / steps)
        report = dict(weight=self.weight, completion_weight=self.completion_weight, steps=len(self.calls),
                      load_s=self.load_s, levels=self.levels)
        path.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--training-depth", type=Path, required=True)
    parser.add_argument("--depth-report", type=Path, required=True)
    parser.add_argument("--completion", type=Path)
    parser.add_argument("--depth-weight", type=float, default=.25)
    parser.add_argument("--completion-weight", type=float,
                        help="Use separate measured and completed means with this completed weight")
    args, instant_args = parser.parse_known_args()
    if not np.isfinite(args.depth_weight) or args.depth_weight <= 0:
        parser.error("--depth-weight must be finite and positive")
    if args.completion_weight is not None and (args.completion is None or
            not np.isfinite(args.completion_weight) or args.completion_weight <= 0):
        parser.error("--completion-weight requires --completion and a positive finite weight")
    providers = []

    def prepare(scene, opt, schedule):
        gaussians = scene.gaussians
        plan = schedule.compile(opt, scene.cameras_extent)
        batches, cameras, poses = scene.train_cameras.sample_camera_batches(schedule, opt.iterations)
        provider = DepthGradient(args, batches, cameras)
        state = instantgs.TrainingState.prepare(
            gaussians.training_storage, gaussians.active_sh_degree_ref, scene.background, scene.bg_color,
            scene.cameras_extent, opt, plan, torch.initial_seed(), instantgs.C1, instantgs.C2, batches, cameras, poses,
        )
        state.set_depth_gradient(provider)
        providers.append(provider)
        return state

    native_exit = system_utils.exit_process

    def finish():
        provider, = providers
        provider.report(args.depth_report)
        native_exit()

    instantgs.prepare_training_state = prepare
    system_utils.exit_process = finish
    sys.argv = [sys.argv[0], *instant_args]
    train_surface()


if __name__ == "__main__":
    main()
