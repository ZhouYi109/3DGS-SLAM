#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
python -m pip install --no-index --no-build-isolation --no-deps --target "$PYTHONPATH" "$fast_root"/wheels/*.whl
for module in diff-gaussian-rasterization_fastgs simple-knn fused-ssim; do
    python -m pip install --no-index --no-build-isolation --no-deps --target "$PYTHONPATH" "submodules/$module"
done
python -c 'import torch, torchvision, fused_ssim, gaussian_renderer, simple_knn._C; assert torch.cuda.is_available()'
