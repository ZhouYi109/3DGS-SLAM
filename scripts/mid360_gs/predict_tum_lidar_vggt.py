"""Apply the official LiDAR-VGGT registration routes to frozen E275 Kinect prompts."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import open3d as o3d
import torch
import yaml

from compare_tum_depth_completion import frames, projection, save_json
from models.backends import ReconstructionModel
from models.preprocessing import prepare_images
from Registration import pointcloud, projection_sim3, sim3


def world_anchors(depth, intrinsic, camera_to_world):
    y, x = np.nonzero(depth > 0)
    pixels = np.column_stack((x, y, np.ones(len(x))))
    camera_points = (pixels @ np.linalg.inv(intrinsic).T) * depth[y, x, None]
    return camera_points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def cloud(points, path):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if not o3d.io.write_point_cloud(str(path), pcd):
        raise OSError(f"Cannot write {path}")


def baseline_registration(prediction, anchors, poses, config, work_dir, rng):
    extrinsics = prediction["extrinsic"]
    centers = -np.einsum("nji,nj->ni", extrinsics[:, :, :3], extrinsics[:, :, 3])
    scale, rotation, translation, error, *_ = sim3.compute_pose_sim3(
        centers, poses[:, :3, 3], allow_scale=True
    )
    coarse = np.eye(4)
    coarse[:3, :3] = scale * rotation
    coarse[:3, 3] = translation
    if not np.isfinite(coarse).all() or scale <= 0:
        raise ValueError("Invalid initial pose alignment")
    xyz = prediction["world_points"]
    valid = np.isfinite(xyz).all(axis=-1)
    valid &= prediction["world_points_conf"] >= config["Chunk"]["conf_threshold"]
    xyz = xyz[valid]
    count = int(config["Chunk"]["sample_ratio"] * len(xyz))
    if count < len(xyz):
        xyz = xyz[rng.choice(len(xyz), count, replace=False)]
    with TemporaryDirectory(dir=work_dir, prefix="clouds-") as folder:
        scratch = Path(folder)
        ref, pred = scratch / "ref", scratch / "pred"
        ref.mkdir()
        pred.mkdir()
        cloud(anchors, ref / "chunk_0.pcd")
        cloud(xyz @ coarse[:3, :3].T + translation, pred / "chunk_0.ply")
        reg = config["PCD_sim3"]
        regularization = config["Regularization"]
        result = pointcloud.register_clouds(
            str(ref), str(pred), str(scratch / "transform.txt"), str(scratch / "registered"),
            reg["use_regularization_sim3"], reg["downsample"], reg["use_energy_strategy"],
            reg["use_bbox_strategy"], regularization["alpha"], regularization["beta"],
            reg["max_sim3_iterations"], reg["min_sim3_iterations"], reg["scale_tolerance"],
            0.10, reg["icp_tolerance"], reg["icp_max_iterations"],
            config["Downsample"]["vggt_voxel_size"], 0.025,
        )[0]
    transform = np.asarray(result["transform"]) @ coarse
    return transform, dict(
        coarse_scale=float(scale), coarse_pose_error_m=float(error),
        icp_fitness=result["fitness"], icp_rmse_m=result["inlier_rmse"],
        registration_cloud_points=count,
    )


def correspondence_registration(prediction, prepared, anchors, intrinsic, poses, image_hw, rng):
    source, target, view_counts = [], [], []
    for index, pose in enumerate(poses):
        camera = (anchors - pose[:3, 3]) @ pose[:3, :3]
        ids, uv = projection_sim3.project_visible(camera, intrinsic, image_hw)
        transform = prepared.pixel_transform[index]
        uv = uv @ transform[:2, :2].T + transform[:2, 2]
        confidence = prediction["world_points_conf"][index]
        min_confidence = max(0.75, np.percentile(confidence[np.isfinite(confidence)], 25))
        xyz, usable = projection_sim3.sample_pointmap(
            prediction["world_points"][index], confidence, prediction["depth"][index],
            uv, min_confidence=min_confidence, max_depth_jump=0.05,
        )
        matched = anchors[ids[usable]]
        if len(xyz) > 2000:
            selected = rng.choice(len(xyz), 2000, replace=False)
            xyz, matched = xyz[selected], matched[selected]
        source.append(xyz)
        target.append(matched)
        view_counts.append(len(xyz))
    estimate = projection_sim3.ransac_sim3(
        np.concatenate(source), np.concatenate(target), threshold=0.10, min_inliers=100,
    )
    return estimate.matrix, dict(pairs_per_view=view_counts, inliers=int(estimate.inliers.sum()))


def render_query(prediction, transform, intrinsic, pose, image_hw):
    xyz = prediction["world_points"][0]
    valid = np.isfinite(xyz).all(axis=-1) & (prediction["world_points_conf"][0] >= 0.75)
    aligned = xyz[valid] @ transform[:3, :3].T + transform[:3, 3]
    camera = (aligned - pose[:3, 3]) @ pose[:3, :3]
    ids, uv = projection_sim3.project_visible(camera, intrinsic, image_hw, min_depth=0)
    x, y = np.floor(uv + 0.5).astype(int).T
    depth = np.zeros(image_hw, dtype=np.float32)
    if len(ids) > 0:
        depth[y, x] = camera[ids, 2]
        return projection(depth), len(ids)
    return depth, 0


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    info = json.loads((args.inputs / "inputs.json").read_text())
    if [row["frame"] for row in info["frames"]] != frames(args.data, "test"):
        raise ValueError("Frozen queries differ from the E226 test list")
    intrinsic = np.array(info["intrinsics"])
    training = set(frames(args.data, "train"))
    args.output.mkdir(parents=True, exist_ok=False)
    methods = ("baseline", "correspondence")
    registration_s = dict.fromkeys(methods, 0.)
    for method in methods:
        (args.output / method).mkdir()
    tick = perf_counter()
    model = ReconstructionModel("vggt", "cuda", args.checkpoint)
    torch.cuda.synchronize()
    model_load = perf_counter() - tick
    print(f"Loaded VGGT in {model_load:.3f}s", flush=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    inference_s, query_setup_s = 0., 0.
    diagnostics = []
    queries = info["frames"][:args.limit]
    for index, row in enumerate(queries):
        tick = perf_counter()
        name = row["frame"]
        neighbors = row["sources"][:3]
        if len(neighbors) != 3 or not set(neighbors) <= training:
            raise ValueError(f"{name}: expected three training source images")
        views = [name, *neighbors]
        poses = np.asarray([info["poses"][frame] for frame in views])
        hint = np.load(args.inputs / f"{name}.npy")
        anchors = world_anchors(hint, intrinsic, poses[0])
        query_setup_s += perf_counter() - tick
        tick = perf_counter()
        prepared = prepare_images([args.data / "images" / frame for frame in views], "vggt")
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            prediction = model.predict(prepared.images.to("cuda"))
        inference_s += perf_counter() - tick
        metrics = dict(frame=name, views=views, anchors=len(anchors))
        for method in methods:
            tick = perf_counter()
            rng = np.random.default_rng(index)
            try:
                if method == "baseline":
                    transform, stats = baseline_registration(
                        prediction, anchors, poses, config, args.output, rng
                    )
                else:
                    transform, stats = correspondence_registration(
                        prediction, prepared, anchors, intrinsic, poses, hint.shape, rng
                    )
                depth, zbuffer_pixels = render_query(prediction, transform, intrinsic, poses[0], hint.shape)
                stats.update(zbuffer_pixels=zbuffer_pixels, scale=float(np.linalg.norm(transform[0, :3])))
            except (ValueError, np.linalg.LinAlgError) as exc:
                print(f"{name} {method}: {exc}", file=sys.stderr, flush=True)
                depth, stats = np.zeros_like(hint), dict(failure=str(exc))
            np.save(args.output / method / f"{name}.npy", depth)
            registration_s[method] += perf_counter() - tick
            metrics[method] = stats
        diagnostics.append(metrics)
        print(f"Completed {index + 1}/{len(queries)}: {name}", flush=True)
    for method in methods:
        save_json(args.output / method / "timing.json", dict(
            frames=len(diagnostics), model_load_s=model_load, inference_s=inference_s,
            query_setup_s=query_setup_s,
            registration_render_write_s=registration_s[method],
            wall_s=model_load + query_setup_s + inference_s + registration_s[method],
        ))
    save_json(args.output / "diagnostics.json", dict(
        frames=diagnostics, input_preparation_s=info["wall_s"],
        both_methods_wall_s=perf_counter() - started,
    ))


if __name__ == "__main__":
    main()
