#!/usr/bin/env bash
set -eo pipefail
scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$HOME/remotecode-bit
data=$root/datasets/mid360/E039
run=E039
inst=$root/InstantGS-repro
fast=$root/FastGS

if [[ ${1:-} == test ]]; then
    backend=$2
    out=$3
    step=$4
    if [[ $backend == fastgs ]]; then
        python -u render.py -m "$out" --skip_train
    else
        python -u render.py -m "$out" --quiet --skip_metrics
    fi
    PYTHONPATH="$inst/src" python "$scripts/render_metrics.py" "$data" "$out" "$step"
    exit
fi

case "$1" in
    instant)
        source "$inst/activate.sh"
        out="$inst/runs/$run"
        train="python -u train.py -s $data -m $out --eval --quiet"
        step=1000
        ;;
    fastgs)
        source "$fast/runtime.sh"
        out="$fast/runs/$run"
        train="python -u train.py -s $data -m $out --eval --iterations 30000 --checkpoint_iterations 0 --save_iterations 30000"
        step=30000
        ;;
    *)
        exit 2
        ;;
esac

if [[ ! -f "$data/sparse/0/points3D.ply" ]]; then
    python "$scripts/prepare_fast_pose.py" "$root/datasets/mid360/E038" "$data"
fi
python "$scripts/measure_run.py" "$out" "$train" "bash $scripts/run_fast_pose.sh test $1 $out $step"
test -s "$out/point_cloud/iteration_$step/point_cloud.ply"
