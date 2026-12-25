#!/usr/bin/env bash
# Materialize a pinned Linux conda environment from files staged on the client.
set -eo pipefail
export IGROOT="${IGROOT:-$HOME/remotecode-bit/InstantGS-repro}"
cd "$IGROOT"
export MAMBA_ROOT_PREFIX="$IGROOT/mamba"
mkdir -p logs
python3 - <<'PY'
import hashlib, pathlib, urllib.parse
root = pathlib.Path.cwd()
urls = []
for line in (root / "source.lock").read_text().splitlines():
    if not line or line.startswith(("#", "@")):
        continue
    u = urllib.parse.urlsplit(line)
    platform, name = u.path.split("/")[-2:]
    package = root / "packages" / platform / name
    if not package.is_file():
        raise FileNotFoundError(package)
    digest = hashlib.md5(usedforsecurity=False)
    with package.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != u.fragment:
        raise ValueError(f"Package does not match source.lock: {name}")
    urls.append(f"{package.as_uri()}#{u.fragment}")
if not urls:
    raise ValueError("Empty source.lock")
(root / "offline.lock").write_text("@EXPLICIT\n" + "\n".join(urls) + "\n")
PY
if [[ ! -x env/bin/python ]]; then
    bin/micromamba create --no-rc --offline -y -p "$IGROOT/env" -f offline.lock
fi
source "$IGROOT/activate.sh"
export MAX_JOBS="${MAX_JOBS:-6}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
nvcc --version
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
tar -xf "$IGROOT/upstream.tar.gz" -C "$stage" --warning=no-timestamp
python -m pip install -v --no-deps --no-build-isolation --no-index "$stage"
python -c 'import torch, _instantgs, instantgs_cuda_context, instantgs_image_loader; print("InstantGS extensions loaded")'
