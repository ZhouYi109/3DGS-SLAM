"""Run ULF-Loc's landmark voting, feature fusion and query solver on E259."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from ob_asset_extensions import cloud_model
from run_ob_baselines import gpu, sync


def main(projects, output):
    start = perf_counter()
    upstream = projects / "ULF-Loc/upstream"
    sys.path.insert(0, str(upstream))
    import ulfloc
    from encoders.feature_extractor import FeatureExtractor
    from scene.gaussian_model import GaussianModel
    from utils.gsfeature_fusion import feature_fusion
    from utils.keypoints_sample import keypoints_vote

    run = projects / "ObjectUpdate/runs/E259"
    visits = [dict(np.load(run / "input" / f"visit{i}.npz")) for i in (2, 3)]
    with np.load(projects / "ObjectUpdate/runs/E260/sam2-v2/fit_masks.npz") as masks:
        target_masks = masks["old"]
    source = visits[0]
    config = yaml.safe_load((upstream / "configs/ulfloc_7scenes.yaml").read_text())
    config["longest_edge"] = 320
    config["dense"]["norm_before_render"] = True
    ulfloc.config = config
    np.random.seed(268)
    torch.manual_seed(268)
    cloud = torch.load(run / "result-v2/gaussians.pt", map_location="cuda", weights_only=True)
    model = cloud_model(cloud, GaussianModel(0))
    model.gaussian_type = "3dgs"
    output.mkdir(parents=True, exist_ok=False)

    def camera(data, i):
        image = gpu(data["rgb"][i, ::2, ::2]).permute(2, 0, 1).contiguous() / 255
        height, width = image.shape[-2:]
        x, y = data["K"].diagonal()[:2] * 2
        w2c = np.linalg.inv(data["poses"][i])
        return SimpleNamespace(R=w2c[:3, :3].T.copy(), T=w2c[:3, 3].copy(),
                               world_view_transform=gpu(w2c.T.copy()), FoVx=2*np.arctan(width/(2*x)),
                               FoVy=2*np.arctan(height/(2*y)), original_image=image,
                               image_width=width, image_height=height, camera_center=gpu(data["poses"][i, :3, 3]),
                               image_name=str(data["indices"][i]))

    fit = int(source["fit"])
    cameras = [camera(source, i) for i in range(fit)]
    masks = {}
    for cam, ids in zip(cameras, target_masks, strict=True):
        background = gpu(np.repeat(np.repeat(ids == 0, 2, 0), 2, 1), torch.bool)
        valid = torch.ones_like(background)
        masks[cam.image_name] = (background, valid, valid)
    scene = SimpleNamespace(getTrainCameras=lambda: cameras)
    prepared = perf_counter()
    extractor = FeatureExtractor("sp").cuda().eval()
    selected = keypoints_vote(extractor, scene, model, masks, str(output), config)
    feature_fusion(extractor, scene, model, selected, masks, str(output), config)
    localizer = ulfloc.ULFLoc(scene, model, masks, str(output), config)
    training_s = sync(prepared)
    queries = []
    evaluated = perf_counter()
    for name, data in zip(("source", "revisit"), visits, strict=True):
        for i in range(int(data["fit"]), len(data["depth"])):
            cam = camera(data, i)
            row = dict(visit=name, frame=int(cam.image_name))
            try:
                pred = localizer.localize(cam, cam.original_image, cam.FoVx, cam.FoVy)
                for stage, outcome in (("coarse", pred["sparse"]), ("dense", pred["dense"][-1])):
                    w2c = np.asarray(outcome["pose_w2c"])
                    if w2c.shape != (4, 4) or not np.isfinite(w2c).all():
                        continue
                    estimate = np.linalg.inv(w2c)
                    truth = data["poses"][i]
                    translation = np.linalg.norm(estimate[:3, 3] - truth[:3, 3])
                    delta = estimate[:3, :3].T @ truth[:3, :3]
                    angle = Rotation.from_matrix(delta).magnitude() * 180 / np.pi
                    row[stage] = dict(translation_mm=float(translation*1000), rotation_deg=float(angle),
                                      inliers=int(outcome["inliers"]))
            except (AttributeError, ValueError, RuntimeError, ZeroDivisionError, np.linalg.LinAlgError, AssertionError) as error:
                row["error"] = str(error)
            queries.append(row)
    evaluation_s = sync(evaluated)
    summary = dict(fit_frames=fit, test_frames=len(queries), training_s=training_s,
                   evaluation_s=evaluation_s, wall_s=sync(start), landmarks=len(selected), queries=queries, phases={})
    for phase in ("source", "revisit"):
        subset = [row for row in queries if row["visit"] == phase]
        summary["phases"][phase] = {}
        for stage in ("coarse", "dense"):
            estimates = [row[stage] for row in subset if stage in row]
            summary["phases"][phase][stage] = dict(
                estimated=len(estimates), total=len(subset),
                success_50mm_5deg=sum(r["translation_mm"] <= 50 and r["rotation_deg"] <= 5 for r in estimates),
                median_translation_mm=float(np.median([r["translation_mm"] for r in estimates])) if estimates else None,
                median_rotation_deg=float(np.median([r["rotation_deg"] for r in estimates])) if estimates else None)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary["phases"], indent=2))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("projects", type=Path)
    args.add_argument("output", type=Path)
    main(**vars(args.parse_args()))
