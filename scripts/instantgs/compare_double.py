"""Compare two InstantGS schedules over identical held-out views."""
import argparse
import filecmp
import json
from pathlib import Path
from statistics import fmean

from double_schedule import MODES, doubled
from summarize import KEYS, SETS, read, verify


def pair(base, run, name, count, n, files):
    a, b = base / name, run / name
    expected = doubled(read(a / "config.json"))
    observed = read(b / "config.json")
    for cfg in (expected, observed):
        cfg.pop("model_path")
        cfg["source_path"] = Path(*Path(cfg["source_path"]).parts[-2:])
    if expected != observed:
        raise ValueError(f"Unexpected changes to {b}/config.json")
    old = verify(a, name, count, n, files)
    new = verify(b, name, count, 2*n, files)
    if files:
        for i in range(old["views"]):
            frame = f"{i:05d}.png"
            gt1 = a / "test" / f"ours_{n}" / "gt" / frame
            gt2 = b / "test" / f"ours_{2*n}" / "gt" / frame
            if not filecmp.cmp(gt1, gt2, shallow=False):
                raise ValueError(f"Ground truth differs for {b}/{frame}")
    return {"baseline": old, "doubled": new}


def aggregate(pairs):
    rows = list(pairs.values())
    stats = {key: {k: fmean(r[key][k] for r in rows) for k in KEYS}
             for key in ("baseline", "doubled")}
    a, b = stats["baseline"], stats["doubled"]
    stats["delta"] = {k: b[k]-a[k] for k in KEYS}
    stats["time_ratio"] = b["train_time_sec"] / a["train_time_sec"]
    stats["views"] = sum(r["baseline"]["views"] for r in rows)
    stats["scenes"] = len(rows)
    return stats


def compare(base, run, files):
    report = {}
    for mode, folder, n in MODES:
        groups, all_rows = {}, {}
        for dataset, scenes in SETS.items():
            rows = {s: pair(base/folder, run/folder, s, count, n, files) for s, count in scenes.items()}
            groups[dataset] = aggregate(rows)
            all_rows.update(rows)
        groups["all"] = aggregate(all_rows)
        report[mode] = {"steps": [n, 2*n], "groups": groups, "scenes": all_rows}
        for dataset, result in groups.items():
            print(mode, dataset, "PSNR Δ %.4f, SSIM Δ %.5f, LPIPS Δ %.5f, time ×%.3f" %
                  (*[result["delta"][k] for k in ("PSNR", "SSIM", "LPIPS")], result["time_ratio"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check-files", action="store_true", help="check PLY, PNG and exact test GT on GPU host")
    args = parser.parse_args()
    result = compare(args.baseline, args.run, args.check_files)
    (args.run / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
