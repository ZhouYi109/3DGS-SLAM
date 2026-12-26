"""Measure training and evaluation commands on one wall clock."""
import json
import shlex
import subprocess
import sys
from pathlib import Path
from time import perf_counter

out = Path(sys.argv[1])
out.mkdir(parents=True)
phases = ("train", "test")
times = {}
started = perf_counter()
for phase, command in zip(phases, sys.argv[2:], strict=True):
    phase_start = perf_counter()
    with (out / f"{phase}.log").open("w") as log:
        subprocess.run(shlex.split(command), check=True, stdout=log, stderr=subprocess.STDOUT)
    times[f"{phase}_wall_s"] = perf_counter() - phase_start
times["total_wall_s"] = perf_counter() - started
(out / "timing.json").write_text(json.dumps(times, indent=2) + "\n")
print(times, flush=True)
