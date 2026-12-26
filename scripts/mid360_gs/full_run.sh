#!/usr/bin/env bash
set -eo pipefail
scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$HOME/remotecode-bit
data=$root/datasets/mid360/E038
run=${2:-E038}
fast=$root/FastGS
case "$1" in
    lm|lic)
        tag=lm
        project=lightning-lm
        if [[ $1 == lic ]]; then tag=fast; project=Gaussian-LIC2; fi
        packets="$data/train-packets"
        mkdir -p "$packets"
        for name in images lm fast; do ln -sfn "$data/$name" "$packets/$name"; done
        ln -sfn "$data/train.txt" "$packets/frames.txt"
        bash "$scripts/map.sh" "$1" "$run" "$packets"
        source "$fast/runtime.sh"
        export PYTHONPATH="$PWD:$PYTHONPATH"
        out="$root/$project/runs/$run"
        python -u "$scripts/render_native.py" "$data" "$out" "$tag"
        iteration=0
        ;;
    instant)
        bash "$scripts/instant.sh" "$run" "$data"
        source "$fast/runtime.sh"
        out="$root/InstantGS-repro/runs/$run"
        iteration=1000
        ;;
    fastgs)
        bash "$fast/run.sh" "$run" 30000 "$data"
        source "$fast/runtime.sh"
        out="$fast/runs/$run"
        iteration=30000
        ;;
    *)
        exit 2
        ;;
esac
python "$fast/score.py" "$data" "$out" "$iteration"
