"""Audit fixed single-map outputs on the original E057 test measurements."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from edge_audit import check, jumps, load
from footprint_audit import score as footprint_score
from plane_audit import reference, score as plane_score


def audit(experiment):
    start = perf_counter()
    root = Path("runs")
    folder = root/experiment
    protocols = json.loads((folder/"build.json").read_text())
    lidar = load(root/"E086/lidar.pt").numpy()
    if len(lidar) != len(protocols["frozen_tests"]):
        raise ValueError("Depth measurements and frozen test manifest disagree")
    pairs = jumps(lidar)
    depth = lidar[np.isfinite(lidar)]
    del lidar
    model_keys = ["E178", "E179", f"{experiment}/adaptive", f"{experiment}/matched"]
    files = {key: root/"E086"/f"{key}.pt" for key in ("E069", "E072")}
    files.update({name: root/name/"depth.pt" for name in model_keys})
    probe = {}
    for key, file in files.items():
        prediction, alpha, target = load(file).numpy().T
        np.testing.assert_array_equal(target, depth)
        probe[key] = prediction, (alpha >= .85) & np.isfinite(prediction)
    shared = np.logical_and.reduce([c[1] for c in probe.values()])
    depth_regions = {"all": np.ones(len(depth), dtype=bool), "near": depth < 5, "far": depth >= 20}
    results = {}
    for key, (prediction, covered) in probe.items():
        regional = {}
        for label, region in depth_regions.items():
            error = prediction[region & shared]-depth[region & shared]
            regional[label] = dict(rays=int(region.sum()), common=len(error),
                                   coverage=float(covered[region].mean()),
                                   mae_m=float(np.abs(error).mean()),
                                   rmse_m=float(np.sqrt((error**2).mean())))
        results[key] = dict(regional=regional, edge=check(files[key], pairs, depth))
    centers, normals = reference()
    for key in model_keys:
        results[key]["plane"] = plane_score(key, centers, normals)
        results[key]["footprint"] = footprint_score(key, centers, normals)
    report = dict(seconds=perf_counter()-start, plane_probes=len(centers), depth_pairs=len(pairs), maps=results)
    (folder/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(args.experiment)
