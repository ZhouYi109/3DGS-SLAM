#!/bin/bash
set -e
r=$HOME/remotecode-bit
source "$r/InstantGS-repro/activate.sh"
g=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64
py=("$g/ld-linux-x86-64.so.2" --library-path "$g:$LD_LIBRARY_PATH" "$CONDA_PREFIX/bin/python" -u)
m=$IGROOT/runs/${1:-E036}
mkdir -p "${m%/*}"
mkdir "$m"
"${py[@]}" train.py -s "${2:-$r/datasets/mid360/E036}" -m "$m" --eval --quiet
"${py[@]}" render.py -m "$m" --quiet
