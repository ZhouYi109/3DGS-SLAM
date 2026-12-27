#!/bin/bash
set -e
source "$HOME/remotecode-bit/slam-deploy/mid360_gs/env.sh"
run_id=${2:-E036}
k=2
evaluate=true
if [[ -n ${3:-} ]]; then
    data=$3
    k=1
    evaluate=false
    export MID360_SKIP_NATIVE_EVAL=1
fi
width=640 height=400 fx=700.0 fy=700.0 cx=320.0 cy=200.0
if [[ -f "$data/intrinsics.txt" ]]; then
    read -r width height fx fy cx cy < "$data/intrinsics.txt"
fi
camera="s/^\([[:space:]]*\)width:.*/\1width: $width/;s/^\([[:space:]]*\)height:.*/\1height: $height/;s/fx: .*/fx: $fx/;s/fy: .*/fy: $fy/;s/cx: .*/cx: $cx/;s/cy: .*/cy: $cy/"
export GLOG_logtostderr=1
lp=$lic/src/Gaussian-LIC/src/lpips
if [[ $1 == lm ]]; then
    out=$r/lightning-lm/runs/$run_id
    mkdir -p "${out%/*}"
    mkdir "$out" "$out/map"
    sed -e '1,/^gs3d:/ { /^gs3d:/!d; }' \
        -e "$camera" \
        -e 's/^    \(d[0-4]\): .*/    \1: 0.0/;s/undistort_image: true/undistort_image: false/' \
        -e 's/total_iters: 60$/total_iters: 5000/;s/refine_cam_poses: true/refine_cam_poses: false/;s/refine_extrinsic: true/refine_extrinsic: false/' \
        -e "s/select_every_k_frame: 5/select_every_k_frame: $k/;s/evaluate_on_save: false/evaluate_on_save: $evaluate/" \
        -e "s|lpips_path: .*|lpips_path: '$lp'|" "$r/lightning-lm/config/bit_r3live_smoke.yaml" > "$out/config.yaml"
    echo "  save_tour_video: false" >> "$out/config.yaml"
    "$loader" --inhibit-rpath '' --library-path "$libs" ./lm "$data" "$out/config.yaml" "$out/map"
elif [[ $1 == lic ]]; then
    out=$r/Gaussian-LIC2/runs/$run_id
    mkdir -p "${out%/*}"
    mkdir "$out" "$out/map"
    sed "$camera;s/select_every_k_frame: 5/select_every_k_frame: $k/" "$lic/src/Gaussian-LIC/config/r3live.yaml" > "$out/config.yaml"
    "$loader" --inhibit-rpath '' --library-path "$libs" ./lic "$data" "$out/config.yaml" "$out/map" "$lp"
else
    exit 2
fi
test -s "$out/map/point_cloud.ply"
echo "Saved $out/map/point_cloud.ply"
