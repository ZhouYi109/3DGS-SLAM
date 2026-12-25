#!/usr/bin/env bash
# Usage: bash benchmark.sh IGS-001
set -eo pipefail
run=${1:?provide a new run ID}
[[ $run =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || exit 2
export IGROOT="${IGROOT:-$HOME/remotecode-bit/InstantGS-repro}"
source "$IGROOT/activate.sh"
root="$IGROOT/runs/$run"
mkdir -p "$IGROOT/runs"
mkdir "$root"
for w in vgg.pth vgg16-397923af.pth; do
  test -s "$TORCH_HOME/hub/checkpoints/$w" || { echo "Missing offline LPIPS weight: $w"; exit 1; }
done
{
  date -u
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  python -c 'import torch, sys; print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())'
  sha256sum "$IGROOT/upstream.tar.gz" "$IGROOT/source.lock"
} > "$root/environment.txt"
for mode in default quality; do
  subdir=eval
  if [[ $mode == quality ]]; then subdir=eval_quality; fi
  { time -p python -u full_eval.py --preset "$mode" --output_path "$root/$subdir"; } > "$root/$mode.log" 2>&1
done
python "$IGROOT/summarize.py" "$root" --check-files
