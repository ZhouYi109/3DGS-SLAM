"""Compare two frozen maps on verified LiDAR rays with common coverage."""
import argparse
import ctypes
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation


def gaussian_tables(center, scales, rotation, opacity):
    if not len(center) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Invalid Gaussian scales or empty map")
    inverse = rotation.transpose(0, 2, 1) / scales[:, :, None]
    radius = 4 * np.linalg.norm(rotation * scales[:, None, :], axis=2)
    params = np.column_stack((center, opacity, inverse.reshape(-1, 9)))
    bounds = np.column_stack((center-radius, center+radius))
    if not np.isfinite(params).all() or np.any((opacity < 0) | (opacity > 1)):
        raise ValueError("Invalid Gaussian parameters")
    return params, bounds


def renderer(path):
    library = ctypes.CDLL(str(path.resolve()))
    matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    render = library.render_native_rays
    render.argtypes = [matrix, matrix, ctypes.c_int, matrix, ctypes.c_int, matrix]
    render.restype = None

    def evaluate(center, scales, rotation, opacity, rays):
        params, bounds = gaussian_tables(center, scales, rotation, opacity)
        result = np.empty((len(rays), 4))
        render(params, bounds, len(params), rays, len(rays), result)
        return result

    toy = evaluate(np.array([[0., 0., 3.], [0., 0., 10.]]), np.ones((2, 3))*.1,
                   np.repeat(np.eye(3)[None], 2, axis=0), np.array([.6, .9]),
                   np.array([[0., 0., 0., 0., 0., 1.], [1., 0., 0., 0., 0., 1.]]))
    np.testing.assert_allclose(toy[0], [.96, (3*.6+10*.36)/.96, 3., 3.])
    np.testing.assert_array_equal(toy[1], [0., np.inf, np.inf, np.inf])
    return evaluate


def summarize(prediction, depth, observation_mask, tolerance, method):
    index, minimum = {"expected_at_25": (1, .25), "first_25": (2, .25),
                      "expected_at_50": (1, .5), "first_50": (3, .5)}[method]
    covered = (prediction[:, 0] >= minimum) & np.isfinite(prediction[:, index])
    error = prediction[:, index] - depth
    early = covered & (error < -tolerance)
    late = covered & (error > tolerance)
    matched = covered & ~(early | late)
    paired = error[observation_mask & covered]
    return dict(early=int(early.sum()), within=int(matched.sum()), late=int(late.sum()),
                missing=int((~covered).sum()), early_by_over_one_m=int((covered & (error < -1.)).sum()),
                common_n=len(paired), common_mae_m=float(np.abs(paired).mean()),
                common_rmse_m=float(np.sqrt(np.square(paired).mean())))


def score(directory, library, models, output):
    from score_tum_rgbd import load_cloud

    start = perf_counter()
    paths = sorted(directory.glob("*.png.npz"))
    if not paths:
        raise ValueError("No verified held-out rays")
    origins, directions, ranges = [], [], []
    for path in paths:
        with np.load(path) as arrays:
            origin = arrays["origin"]
            vector = arrays["endpoint"] - origin
        length = np.linalg.norm(vector, axis=1)
        keep = np.isfinite(length) & (length > .5) & (length < 60.)
        origins.append(origin[keep])
        directions.append(vector[keep] / length[keep, None])
        ranges.append(length[keep])
    rays = np.column_stack((np.concatenate(origins), np.concatenate(directions)))
    depth = np.concatenate(ranges)
    render = renderer(library)
    reference, timings = {}, {}
    point_counts = {}
    for name, model in zip(("A", "B"), models, strict=True):
        clock = perf_counter()
        scene, _ = load_cloud(model)
        center, scales, rotation, opacity = [
            scene[key].detach().cpu().numpy().astype(np.float64)
            for key in ("means", "scales", "quats", "opacities")
        ]
        point_counts[name] = len(center)
        reference[name] = render(center, scales, Rotation.from_quat(rotation[:, [1, 2, 3, 0]]).as_matrix(),
                                 opacity, rays)
        timings[name] = perf_counter()-clock
    output_data = dict(frames=len(paths), rays=len(depth), gaussians=point_counts,
                       seconds_per_map=timings, windows={}, distance_windows={})
    for alpha, field in ((25, 2), (50, 3)):
        paired = np.logical_and.reduce([
            (pred[:, 0] >= alpha/100) & np.isfinite(pred[:, field])
            for pred in reference.values()
        ])
        methods = (f"expected_at_{alpha}", f"first_{alpha}")
        for floor, rate in ((.03, .005), (.05, .01), (.10, .02)):
            tolerance = np.maximum(floor, rate*depth)
            key = f"alpha_{alpha}_floor_{floor}_relative_{rate}"
            output_data["windows"][key] = {
                name: {method: summarize(pred, depth, paired, tolerance, method)
                       for method in methods}
                for name, pred in reference.items()
            }
        for low, high in ((.5, 5.), (5., 20.), (20., 60.)):
            selected = (depth >= low) & (depth < high)
            values = depth[selected]
            tolerance = np.maximum(.05, .01*values)
            key = f"alpha_{alpha}_distance_{low}_{high}"
            output_data["distance_windows"][key] = {
                name: {method: summarize(pred[selected], values, paired[selected], tolerance, method)
                       for method in methods}
                for name, pred in reference.items()
            }
    output_data["total_wall_s"] = perf_counter()-start
    output.write_text(json.dumps(output_data, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rays", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("model", type=Path, nargs=2)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.rays, args.library, args.model, args.output)
