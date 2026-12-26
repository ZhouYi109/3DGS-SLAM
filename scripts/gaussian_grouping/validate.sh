#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
set -u
steps=${1:-7000}
run=${2:-E045}
out="$grouping_root/runs/$run"
dataset="$grouping_root/data/ramen"
mkdir -p "$grouping_root/runs"
mkdir "$out"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
start=$(date +%s.%N)
printf '%s\n' "$start" > "$out/start.timestamp"
python -u train.py -s "$dataset" -m "$out" -r 1 \
    --eval --train_split --iterations "$steps" --port 0 \
    --config_file config/gaussian_dataset/train.json \
    --test_iterations 0 --save_iterations "$steps" > "$out/train.log" 2>&1
trained=$(date +%s.%N)
printf '%s\n' "$trained" > "$out/trained.timestamp"
python -u render.py -m "$out" --skip_train --iteration "$steps" > "$out/render.log" 2>&1
PYTHONPATH="$PWD:$PYTHONPATH" python "$grouping_root/score.py" "$dataset" "$out" "$steps" > "$out/score.log" 2>&1
ended=$(date +%s.%N)
python - "$out" "$start" "$trained" "$ended" <<'PY'
import json
import sys
from pathlib import Path

out, start, trained, ended = sys.argv[1:]
start, trained, ended = map(float, (start, trained, ended))
timing = dict(train=trained-start, test=ended-trained, total=ended-start)
(Path(out) / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
PY
