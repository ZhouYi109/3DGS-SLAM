"""Re-run both full InstantGS presets at twice the duration of each stage."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from summarize import SETS, read

STEPS = (
    "iterations", "sh_degree_iterations", "res_downscale_until_iter", "batch_size_until_iter",
    "sparse_adam_from_iter", "opacity_entropy_window", "opacity_entropy_stride",
    "densification_interval", "densify_from_iter", "densify_until_iter",
    "structure_densification_interval", "opacity_reset_after_structure_densify",
    "prune_iterations", "freq_stats_interval",
)
MODES = (("default", "eval", 1000), ("quality", "eval_quality", 1600))


def doubled(config):
    new = config.copy()
    for key in STEPS:
        v = config[key]
        new[key] = [2*x for x in v] if isinstance(v, list) else 2*v
    return new


def flags(config):
    for key, value in config.items():
        if value is False:
            continue
        yield "--" + key
        if value is not True:
            yield from map(str, value if isinstance(value, list) else [value])


def prepare(base, output, subdir, steps):
    from arguments import add_scene_arguments, add_training_arguments, check_arguments
    from arguments.schedule import training_schedule

    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_scene_arguments(parser, training=True)
    add_training_arguments(parser)
    parser.add_argument("--quiet", action="store_true")
    train = [sys.executable, "-u", "train.py"]
    render = [sys.executable, "-u", "render.py"]
    jobs = []
    for scenes in SETS.values():
        for name in scenes:
            cfg = read(base / subdir / name / "config.json")
            if cfg["iterations"] != steps or not cfg["eval"] or cfg["metrics_only"] or cfg["skip_lpips"]:
                raise ValueError(f"Expected a full {steps}-step baseline for {name}")
            dest = output / subdir / name
            cfg["source_path"] = str(Path(cfg["source_path"]).resolve(strict=True))
            cfg["model_path"] = str(dest)
            new = doubled(cfg)
            tokens = list(flags(new))
            job = parser.parse_args(tokens)
            before = training_schedule(argparse.Namespace(**cfg))
            after = training_schedule(job)
            if (vars(job) != new or after.iteration_plan[::2] != before.iteration_plan
                    or after.sh_degrees != {2*i: v for i, v in before.sh_degrees.items()}
                    or after.density_iterations != {2*i: v for i, v in before.density_iterations.items()}):
                raise ValueError(f"Schedule mismatch for {name}")
            jobs.append(job)
            train.extend(["--scene", *tokens])
            render.extend(["--scene", "-m", str(dest), "--iteration", str(2*steps)])
    check_arguments(jobs)
    return train, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))  # activated upstream source directory
    out = args.output.resolve()
    runs = {mode: prepare(args.baseline, out, folder, n) for mode, folder, n in MODES}
    print("Verified both schedules and all baseline configs.", flush=True)
    if args.check_only:
        return
    out.mkdir(parents=True, exist_ok=False)
    (out / "commands.json").write_text(json.dumps(runs, indent=2))
    with (out / "environment.txt").open("w") as env:
        subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                       stdout=env, check=True)
        subprocess.run([sys.executable, "-c", "import sys,torch; print(sys.version,torch.__version__,torch.version.cuda)"],
                       stdout=env, check=True)
    for mode, commands in runs.items():
        with (out / f"{mode}.log").open("w") as log:
            start = time.perf_counter()
            for command in commands:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"real {time.perf_counter()-start:.2f}", file=log)
        print(f"{mode} complete", flush=True)


if __name__ == "__main__":
    main()
