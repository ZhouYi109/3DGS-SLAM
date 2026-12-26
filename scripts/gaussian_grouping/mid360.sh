#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
set -u
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
steps=${1:-7000}
run=${2:-E047}
input="$HOME/remotecode-bit/datasets/mid360/E038"
dataset="$grouping_root/data/mid360-lm-uncapped"
masks="$grouping_root/data/mid360-deva-uncapped"
out="$grouping_root/runs/$run"
deva="$grouping_root/mask-deps/Tracking-Anything-with-DEVA"
mkdir -p "$out"
start=$(date +%s.%N)
python "$grouping_root/mid360.py" link "$input" "$dataset"
if [[ ! -f "$dataset/masks.json" ]]; then
    for weight in resnet18-5c106cde.pth resnet50-19c8e357.pth; do
        test -s "$TORCH_HOME/hub/checkpoints/$weight" || {
            printf 'Missing local Torch checkpoint %s\n' "$weight" >&2
            exit 1
        }
    done
    PYTHONPATH="$grouping_root/mask-deps:$deva:$PYTHONPATH" \
        python -u "$deva/demo/demo_automatic.py" \
        --model "$grouping_root/DEVA-propagation.pth" \
        --MOBILE_SAM_CHECKPOINT_PATH "$grouping_root/mobile_sam.pt" \
        --sam_variant mobile --img_path "$dataset/images_train" --output "$masks" \
        --amp --temporal_setting semionline --size 400 --chunk_size 2 \
        --max_num_objects -1 --SAM_NUM_POINTS_PER_SIDE 32 \
        --suppress_small_objects --SAM_PRED_IOU_THRESHOLD 0.7 > "$out/masks.log" 2>&1
    python "$grouping_root/mid360.py" masks "$input" "$dataset" "$masks/Annotations"
fi
ready=$(date +%s.%N)
python -u train.py -s "$dataset" -m "$out" -r 1 --data_device cpu \
    --eval --train_split --iterations "$steps" --port 0 \
    --config_file config/gaussian_dataset/train.json \
    --test_iterations 0 --save_iterations "$steps" > "$out/train.log" 2>&1
trained=$(date +%s.%N)
python -u render.py -m "$out" --skip_train --iteration "$steps" > "$out/render.log" 2>&1
PYTHONPATH="$PWD:$PYTHONPATH" python "$grouping_root/score.py" "$dataset" "$out" "$steps" > "$out/score.log" 2>&1
ended=$(date +%s.%N)
python - "$out" "$start" "$ready" "$trained" "$ended" <<'PY'
import json
import sys
from pathlib import Path

out, *stamps = sys.argv[1:]
start, ready, trained, ended = map(float, stamps)
timing = dict(preparation=ready-start, train=trained-ready, test=ended-trained,
              total=ended-start)
(Path(out) / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
PY
