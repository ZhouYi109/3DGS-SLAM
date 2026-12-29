"""Compare MID360 camera tracks and local self-estimated InfiniSplat v2 poses."""

import argparse
import csv
import json
import time
import zlib
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


FAST = "FAST-LIVO2"
LM = "Lightning-LM"
COLMAP = "COLMAP"
INFINI = "InfiniSplat v2"
REFERENCE_TRACKS = {
    FAST: "FAST-LIVO2/runs/mid360-qvaD37Ef/imu.tum",
    LM: "lightning-lm/runs/mid360-0OsNvUfY/imu.tum",
    COLMAP: "COLMAP/E035/global_poses/camera_m.tum",
}


def sample_track(track, stamps):
    if np.any(np.diff(track[:, 0]) <= 0) or not track[0, 0] <= stamps[0] <= stamps[-1] <= track[-1, 0]:
        raise ValueError("Timestamps out of bounds or unordered")
    poses = np.broadcast_to(np.eye(4), (len(stamps), 4, 4)).copy()
    poses[:, :3, 3] = np.column_stack([np.interp(stamps, track[:, 0], xyz) for xyz in track[:, 1:4].T])
    poses[:, :3, :3] = Slerp(track[:, 0], Rotation.from_quat(track[:, 4:]))(stamps).as_matrix()
    return poses


def read_references(root, stamps, interpolate_colmap):
    contents = (root / "datasets/mid360/calib.json").read_text(encoding="utf-8")
    extrinsic = json.JSONDecoder().raw_decode(contents)[0]["results"]["T_lidar_camera"]
    imu_from_camera = np.eye(4)
    imu_from_camera[:3, :3] = Rotation.from_quat(extrinsic[3:]).as_matrix()
    imu_from_camera[:3, 3] = np.array(extrinsic[:3]) + [-0.011, -0.02329, 0.04412]
    poses = {}
    for name, path in REFERENCE_TRACKS.items():
        track = np.loadtxt(root / path)
        if name != COLMAP:
            poses[name] = sample_track(track, stamps + 0.0004) @ imu_from_camera
        elif interpolate_colmap:
            poses[name] = sample_track(track, stamps)
        else:
            idx = np.searchsorted(track[:, 0], stamps)
            idx = np.clip(idx, 1, len(track) - 1)
            nearest = np.where(abs(track[idx - 1, 0] - stamps) < abs(track[idx, 0] - stamps), idx - 1, idx)
            if len(np.unique(nearest)) != len(stamps) or np.max(abs(track[nearest, 0] - stamps)) > 1e-6:
                raise ValueError("Expected exact original RGB timestamps in E035 COLMAP track")
            poses[name] = sample_track(track, track[nearest, 0])
    return poses


def transform(poses, scale, rotation, translation):
    out = poses.copy()
    out[:, :3, :3] = rotation @ poses[:, :3, :3]
    out[:, :3, 3] = scale * (poses[:, :3, 3] @ rotation.T) + translation
    return out


def aligned_to(poses, target, num_fit, fit_scale):
    source, dest = poses[:num_fit, :3, 3], target[:num_fit, :3, 3]
    src, dst = source - source.mean(axis=0), dest - dest.mean(axis=0)
    u, _, vh = np.linalg.svd(dst.T @ src)
    correction = np.diag([1, 1, np.linalg.det(u @ vh)])
    rotation = u @ correction @ vh
    rotated = src @ rotation.T
    scale = float(np.sum(rotated * dst) / np.sum(src**2)) if fit_scale else 1.0
    offset = dest.mean(axis=0) - scale * (rotation @ source.mean(axis=0))
    return transform(poses, scale, rotation, offset), scale


def rotation_degrees(a, b):
    return Rotation.from_matrix(a @ np.swapaxes(b, -1, -2)).magnitude() * (180.0 / np.pi)


def stitch(groups, windows, names, max_shared=None):
    """Chain window gauges through shared image centers and camera orientations."""
    registered = [{frame: pose for frame, pose in zip(groups[0], windows[0], strict=True)}]
    links = []
    global_scale = 1.0
    for idx in range(1, len(groups)):
        source = dict(zip(groups[idx], windows[idx], strict=True))
        previous = registered[-1]
        shared = sorted(source.keys() & previous.keys())
        if max_shared is not None and len(shared) > max_shared:
            start = (len(shared) - max_shared) // 2
            shared = shared[start:start + max_shared]
        if len(shared) < 2:
            raise ValueError(f"Window {idx} has fewer than two shared anchor frames")
        src = np.stack([source[key] for key in shared])
        dst = np.stack([previous[key] for key in shared])
        rotations = dst[:, :3, :3] @ src[:, :3, :3].transpose(0, 2, 1)
        rotation = Rotation.from_matrix(rotations).mean().as_matrix()
        p, q = src[:, :3, 3], dst[:, :3, 3]
        p_centered, q_centered = p - p.mean(axis=0), q - q.mean(axis=0)
        src_baseline, dst_baseline = np.linalg.norm(p_centered), np.linalg.norm(q_centered)
        if min(src_baseline, dst_baseline) <= 0:
            raise ValueError(f"Window {idx} has a zero shared baseline")
        # Estimate positive scale from shared distances. Report direction disagreement
        # separately so that a reversed displacement never turns into a negative scale.
        new_scale = dst_baseline / src_baseline
        rotated = p_centered @ rotation.T
        cosine = np.clip(np.sum(rotated * q_centered) / (src_baseline * dst_baseline), -1.0, 1.0)
        gap = np.linalg.norm(new_scale * rotated - q_centered) / dst_baseline
        offset = q.mean(axis=0) - new_scale * (rotation @ p.mean(axis=0))
        estimates = transform(windows[idx], new_scale, rotation, offset)
        registered.append(dict(zip(groups[idx], estimates, strict=True)))
        links.append({
            "submap": idx, "overlap": len(shared), "left_frame": shared[0],
            "right_frame": shared[-1], "local_scale_ratio": float(new_scale / global_scale),
            "scale_to_first_window": float(new_scale), "center_residual_over_baseline": float(gap),
            "direction_deg": float(np.degrees(np.arccos(cosine))),
            "orientation_disagreement_deg": float(rotation_degrees(rotations, rotation).max()),
        })
        global_scale = new_scale
    copies = {name: [] for name in names}
    for window in registered:
        for name, pose in window.items():
            copies[name].append(pose)
    output = []
    for name in names:
        stack = np.stack(copies[name])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_matrix(stack[:, :3, :3]).mean().as_matrix()
        pose[:3, 3] = stack[:, :3, 3].mean(axis=0)
        output.append(pose)
    return np.stack(output), links


def error(a, b):
    position = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)
    angle = rotation_degrees(a[:, :3, :3], b[:, :3, :3])
    return position, angle


def summarize_track(poses, fast):
    positions = poses[:, :3, 3]
    position, angle = error(poses, fast)
    return {
        "translation_rmse_m": float(np.sqrt(np.mean(position**2))),
        "translation_median_m": float(np.median(position)),
        "translation_p95_m": float(np.percentile(position, 95)),
        "rotation_mean_deg": float(angle.mean()),
        "rotation_median_deg": float(np.median(angle)),
        "path_length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
        "end_displacement_m": float(np.linalg.norm(positions[-1] - positions[0])),
        "end_rotation_from_start_deg": float(rotation_degrees(poses[-1, :3, :3], poses[0, :3, :3])),
    }


def local_errors(groups, windows, references, names):
    indices = {name: index for index, name in enumerate(names)}
    rows = []
    for segment, (group, poses) in enumerate(zip(groups, windows, strict=True)):
        for left, right in pairwise(range(len(group))):
            start, end = indices[group[left]], indices[group[right]]
            relative = np.linalg.inv(poses[left]) @ poses[right]
            # Fix moving pairs from one common reference before computing the other comparisons.
            motion = np.linalg.norm(references[FAST][end, :3, 3] - references[FAST][start, :3, 3])
            for method, reference in references.items():
                target = np.linalg.inv(reference[start]) @ reference[end]
                p, q = relative[:3, 3], target[:3, 3]
                direction = None
                if motion >= 0.2 and min(np.linalg.norm(p), np.linalg.norm(q)) > 1e-12:
                    cosine = np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q))
                    direction = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
                rows.append({
                    "submap": segment, "from": group[left], "to": group[right], "reference": method,
                    "fast_baseline_m": float(motion),
                    "rotation_deg": float(rotation_degrees(relative[:3, :3], target[:3, :3])),
                    "direction_deg": direction,
                })
    result = {}
    for method in references:
        matched = [row for row in rows if row["reference"] == method]
        angles = [row["rotation_deg"] for row in matched]
        directions = [row["direction_deg"] for row in matched if row["direction_deg"] is not None]
        result[method] = {
            "all_pair_observations": len(angles),
            "unique_adjacent_pairs": len({(row["from"], row["to"]) for row in matched}),
            "moving_pair_observations": len(directions),
            "direction_median_deg": float(np.median(directions)),
            "direction_p90_deg": float(np.percentile(directions, 90)),
            "relative_rotation_median_deg": float(np.median(angles)),
            "relative_rotation_p90_deg": float(np.percentile(angles, 90)),
        }
    return result, rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def jump_octaves(link):
    return float(abs(np.log2(float(link["local_scale_ratio"]))))


def jump_stats(links):
    jumps = [jump_octaves(link) for link in links]
    return {
        "links": len(jumps),
        "jumps_over_factor_two": sum(jump > 1 for jump in jumps),
        "median_absolute_log2_ratio": float(np.median(jumps)) if jumps else None,
        "p90_absolute_log2_ratio": float(np.percentile(jumps, 90)) if jumps else None,
    }


def compare_shared_links(baseline, links):
    previous = {
        (row["left_frame"], row["right_frame"]): row for row in baseline if int(row["overlap"]) == 2
    }
    matched = []
    for link in links:
        key = (link["left_frame"], link["right_frame"])
        if link["overlap"] == 2 and key in previous:
            matched.append((previous[key], link))
    weak = [(old, new) for old, new in matched if new["fast_shared_baseline_m"] < 0.2]
    return {
        label: {
            "four_view": jump_stats([old for old, _ in pairs]),
            "current": jump_stats([new for _, new in pairs]),
        }
        for label, pairs in [("all_matched", matched), ("weak_matched", weak)]
    }


def plot(output, tracks, prefix, stamps, links, names, views, four_view_dir, baseline_links):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(fig)
    global_ax, prefix_ax, error_ax, scale_ax = fig.subplots(2, 2).flat
    colors = dict(zip(tracks, ["#253843", "#247f6c", "#4467ae", "#dc6a33"], strict=True))
    tracks = tracks.copy()
    prefix_tracks = {**tracks, INFINI: prefix}
    if four_view_dir:
        colors["InfiniSplat v2 (4 views)"] = "#8960ab"
        for filename, collection in [("infinisplat.tum", tracks), ("infinisplat_prefix_fit.tum", prefix_tracks)]:
            tum = np.loadtxt(four_view_dir / filename)
            if len(tum) != len(stamps) or np.max(abs(tum[:, 0] - (stamps + 0.0004))) > 1e-6:
                raise ValueError("Four-view track timestamps differ from the comparison frames")
            poses = sample_track(tum, tum[:, 0])
            collection["InfiniSplat v2 (4 views)"] = poses
    display_name = f"{INFINI} ({views} views)"
    # Plot in a horizontal basis derived from the FAST-LIVO2 trajectory, with
    # the same basis for every method and both panels.
    reference = tracks[FAST][:, :3, 3]
    _, _, axes = np.linalg.svd(reference - reference.mean(axis=0), full_matrices=False)
    for ax, variants, title in [
        (global_ax, tracks, "A   Trajectories after full-sequence alignment"),
        (prefix_ax, prefix_tracks, "B   InfiniSplat aligned on the first 66 frames"),
    ]:
        for method, poses in variants.items():
            xy = (poses[:, :3, 3] - reference[0]) @ axes[:2].T
            label = display_name if method == INFINI else method
            ax.plot(*xy.T, label=label, color=colors[method], lw=1.35, alpha=0.86)
            ax.scatter(*xy[-1], color=colors[method], s=19, zorder=5)
        ax.set_title(title, loc="left")
        ax.set(xlabel="Track plane axis 1 (m)", ylabel="Track plane axis 2 (m)")
        ax.set_aspect("equal", adjustable="datalim")
    global_ax.legend(fontsize=8, loc="best")
    seconds = stamps - stamps[0]
    for method in tracks:
        if method == FAST:
            continue
        position, _ = error(tracks[method], tracks[FAST])
        error_ax.plot(seconds, position, color=colors[method], lw=1.35)
    error_ax.set(title="C   Position difference from FAST-LIVO2", xlabel="Elapsed time (s)", ylabel="Difference (m)")
    elapsed = dict(zip(names, seconds, strict=True))
    configs = [(links, colors[INFINI])]
    if four_view_dir:
        configs.insert(0, (baseline_links, colors["InfiniSplat v2 (4 views)"]))
    for rows, color in configs:
        time_s = np.array([(elapsed[row["left_frame"]] + elapsed[row["right_frame"]]) / 2 for row in rows])
        jumps = np.array([jump_octaves(row) for row in rows])
        low = np.array([float(row["fast_shared_baseline_m"]) < 0.2 for row in rows])
        scale_ax.scatter(time_s[low], jumps[low], s=18, color=color, alpha=0.8)
        scale_ax.scatter(time_s[~low], jumps[~low], s=12, facecolors="none", edgecolors=color, alpha=0.65)
    scale_ax.axhline(1, color="0.4", ls=":", lw=1)
    scale_ax.set(title="D   Scale jumps (filled marks: shared baseline < 0.2 m)", xlabel="Elapsed time (s)",
                 ylabel="Absolute log2 scale ratio")
    for ax in [global_ax, prefix_ax, error_ax, scale_ax]:
        ax.grid(alpha=0.2)
    fig.savefig(output / "trajectories.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="remotecode-bit deployment directory")
    parser.add_argument("poses", type=Path, help="Compressed JSON returned by the pose runner")
    parser.add_argument("output", type=Path)
    parser.add_argument("--archived-protocol", type=Path, help="Use the archived E055 anchors as a separate check")
    parser.add_argument("--four-view-dir", type=Path, help="Exact-frame four-view comparison directory")
    parser.add_argument("--inference-wall-log", type=Path, help="Remote inference command wall seconds")
    args = parser.parse_args()
    start = time.perf_counter()
    data = json.loads(zlib.decompress(args.poses.read_bytes()))
    archived = args.archived_protocol is not None
    if archived:
        protocol = json.loads(args.archived_protocol.read_text(encoding="utf-8"))
        names = protocol["keyframes"]
        groups = [window["keys"] for window in protocol["submaps"]]
        windows = np.asarray([data["scenes"][f"submap-{i:03}"] for i in range(len(groups))])
        stamps = np.array([data["stamps"][name] * 1e-9 for name in names])
    else:
        names = list(data["stamps_ns"])
        groups = [window["frames"] for window in data["windows"]]
        windows = np.asarray([window["c2w"] for window in data["windows"]])
        stamps = np.array([data["stamps_ns"][name] * 1e-9 for name in names])
    views = data.get("views", 4)
    overlap = data.get("overlap", 2)
    windows_shape = (len(groups), views, 4, 4)
    if len(names) != 331 or windows.shape != windows_shape or not np.isfinite(windows).all():
        raise ValueError("Unexpected MID360 camera input shape or invalid poses")
    if sorted({name for group in groups for name in group}) != names:
        raise ValueError("Window frame coverage differs from the ordered frame manifest")
    if not np.allclose(windows[..., 3, :], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Expected homogeneous camera-to-world poses")
    references = read_references(args.root, stamps, archived)
    stitched, links = stitch(groups, windows, names)
    fast = references[FAST]
    fast_centers = dict(zip(names, fast[:, :3, 3], strict=True))
    for link in links:
        link["fast_shared_baseline_m"] = float(np.linalg.norm(
            fast_centers[link["right_frame"]] - fast_centers[link["left_frame"]]
        ))
    weak_links = [link for link in links if link["fast_shared_baseline_m"] < 0.2]
    abnormal_scales = [link for link in links if not 0.5 <= link["local_scale_ratio"] <= 2]
    baseline_links = []
    if args.four_view_dir:
        with (args.four_view_dir / "submap_links.csv").open(newline="", encoding="utf-8") as stream:
            baseline_links = list(csv.DictReader(stream))
    # Put all tracks in the same gauge, preserving the SLAM/COLMAP metric scales.
    fitted = {FAST: fast}
    for method in [LM, COLMAP]:
        fitted[method], _ = aligned_to(references[method], fast, len(names), fit_scale=False)
    fitted[INFINI], all_scale = aligned_to(stitched, fast, len(names), fit_scale=True)
    prefix_count = 66
    prefix, prefix_scale = aligned_to(stitched, fast, prefix_count, fit_scale=True)
    local, local_rows = local_errors(groups, windows, references, names)
    summary = {
        "frames": len(names), "submaps": len(groups), "views": views, "nominal_overlap": overlap,
        "first_frame": names[0], "last_frame": names[-1],
        "duration_s": float(stamps[-1] - stamps[0]), "colmap_interpolated": archived,
        "global_vs_fast": {method: summarize_track(poses, fast) for method, poses in fitted.items()},
        "infinisplat_vs_baselines_after_shared_alignment": {
            method: summarize_track(fitted[INFINI], fitted[method]) for method in references
        },
        "local_infinisplat_vs_baselines": local,
        "global_sim3_scale_m_per_first_window_unit": all_scale,
        "prefix_frame_count": prefix_count,
        "prefix_sim3_scale_m_per_first_window_unit": prefix_scale,
        "prefix_fit_remaining_frames_vs_fast": summarize_track(prefix[prefix_count:], fast[prefix_count:]),
        "stitch": {
            "links": len(links), "last_scale_to_first_window": links[-1]["scale_to_first_window"],
            "scale_to_first_window_min": min(link["scale_to_first_window"] for link in links),
            "scale_to_first_window_max": max(link["scale_to_first_window"] for link in links),
            "links_scale_outside_half_to_twice": len(abnormal_scales),
            "links_with_fast_baseline_under_0_2m": len(weak_links),
            "abnormal_scale_links_with_fast_baseline_under_0_2m": sum(
                link["fast_shared_baseline_m"] < 0.2 for link in abnormal_scales
            ),
            "links_direction_over_90_deg": sum(link["direction_deg"] > 90 for link in links),
            "link_direction_median_deg": float(np.median([link["direction_deg"] for link in links])),
            "all_scale_jumps": jump_stats(links),
            "weak_scale_jumps": jump_stats(weak_links),
        },
    }
    if baseline_links and overlap == 2:
        summary["against_four_view_using_identical_two_anchor_links"] = compare_shared_links(baseline_links, links)
    if overlap > 2:
        # Reuse the exact same windows to isolate the role of extra shared anchors.
        center_stitched, center_links = stitch(groups, windows, names, max_shared=2)
        center_full, _ = aligned_to(center_stitched, fast, len(names), fit_scale=True)
        center_prefix, _ = aligned_to(center_stitched, fast, prefix_count, fit_scale=True)
        weak_ids = {link["submap"] for link in weak_links}
        summary["two_center_anchors_same_windows"] = {
            "global_vs_fast": summarize_track(center_full, fast),
            "prefix_fit_remaining_frames_vs_fast": summarize_track(center_prefix[prefix_count:], fast[prefix_count:]),
            "all_scale_jumps": jump_stats(center_links),
            "weak_scale_jumps_using_full_overlap_baseline_mask": jump_stats(
                [link for link in center_links if link["submap"] in weak_ids]
            ),
        }
    if not archived:
        summary["inference_timing_s"] = {
            "setup": data["setup_s"], "through_inference": data["through_inference_s"],
            "summed_windows": sum(window["elapsed_s"] for window in data["windows"]),
            "median_window": float(np.median([window["elapsed_s"] for window in data["windows"]])),
        }
        if args.inference_wall_log:
            summary["inference_timing_s"]["command_wall"] = float(args.inference_wall_log.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "local_pairs.csv", local_rows)
    write_csv(args.output / "submap_links.csv", links)
    output_tracks = dict(zip(["fastlivo2", "lightning_lm", "colmap", "infinisplat"], fitted.values(), strict=True))
    output_tracks["infinisplat_prefix_fit"] = prefix
    for label, poses in output_tracks.items():
        t = stamps + 0.0004
        rows = np.column_stack([t, poses[:, :3, 3], Rotation.from_matrix(poses[:, :3, :3]).as_quat()])
        np.savetxt(args.output / f"{label}.tum", rows, fmt="%.9f")
    plot(args.output, fitted, prefix, stamps, links, names, views, args.four_view_dir, baseline_links)
    summary["comparison_wall_s"] = time.perf_counter() - start
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
