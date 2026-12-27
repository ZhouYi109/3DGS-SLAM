#!/usr/bin/env bash
set -eo pipefail
root=$HOME/remotecode-bit
scripts=$root/slam-deploy/mid360_gs
backend=$1
run=$2
data=$3

case "$backend" in
    lm|lic)
        packets=$data/native
        mkdir -p "$packets"
        ln -sfn "$data/images" "$packets/images"
        ln -sfn "$data/training_packets" "$packets/lm"
        ln -sfn "$data/training_packets" "$packets/fast"
        ln -sfn "$data/train.txt" "$packets/frames.txt"
        printf '640 480 525.0 525.0 320.0 240.0\n' > "$packets/intrinsics.txt"
        bash "$scripts/map.sh" "$backend" "$run" "$packets"
        ;;
    instant)
        source "$root/InstantGS-repro/activate.sh"
        lib=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64
        out=$IGROOT/runs/$run
        mkdir "$out"
        "$lib/ld-linux-x86-64.so.2" --library-path "$lib:$LD_LIBRARY_PATH" \
            "$CONDA_PREFIX/bin/python" -u train.py -s "$data" -m "$out" --eval --quiet
        test -s "$out/point_cloud/iteration_1000/point_cloud.ply"
        ;;
    fastgs)
        source "$root/FastGS/runtime.sh"
        source_data=$root/FastGS/data/$run
        out=$root/FastGS/runs/$run
        python "$root/FastGS/prepare.py" "$data" "$source_data"
        mkdir "$out"
        python -u train.py -s "$source_data" -m "$out" --eval --iterations 30000 \
            --test_iterations 0 --checkpoint_iterations 0 --save_iterations 30000
        test -s "$out/point_cloud/iteration_30000/point_cloud.ply"
        ;;
    *) exit 2 ;;
esac
