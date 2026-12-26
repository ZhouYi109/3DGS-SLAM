#!/bin/bash
set -e
source "$HOME/remotecode-bit/slam-deploy/mid360_gs/env.sh"
run_id=${2:-E036}
export GLOG_logtostderr=1
lp=$lic/src/Gaussian-LIC/src/lpips
if [[ $1 == lm ]]; then
    out=$r/lightning-lm/runs/$run_id
    mkdir -p "${out%/*}"
    mkdir "$out" "$out/map"
    sed -e '1,/^gs3d:/ { /^gs3d:/!d; }' \
        -e 's/height: 512/height: 400/;s/fx: .*/fx: 700.0/;s/fy: .*/fy: 700.0/;s/cx: .*/cx: 320.0/;s/cy: .*/cy: 200.0/' \
        -e 's/^    \(d[0-4]\): .*/    \1: 0.0/;s/undistort_image: true/undistort_image: false/' \
        -e 's/select_every_k_frame: 5/select_every_k_frame: 2/;s/total_iters: 60$/total_iters: 5000/;s/refine_cam_poses: true/refine_cam_poses: false/;s/refine_extrinsic: true/refine_extrinsic: false/;s/evaluate_on_save: false/evaluate_on_save: true/' \
        -e "s|lpips_path: .*|lpips_path: '$lp'|" "$r/lightning-lm/config/bit_r3live_smoke.yaml" > "$out/config.yaml"
    echo "  save_tour_video: false" >> "$out/config.yaml"
    "$loader" --inhibit-rpath '' --library-path "$libs" ./lm "$data" "$out/config.yaml" "$out/map"
elif [[ $1 == lic ]]; then
    out=$r/Gaussian-LIC2/runs/$run_id
    mkdir -p "${out%/*}"
    mkdir "$out" "$out/map"
    sed 's/height: 512/height: 400/;s/fx: .*/fx: 700.0/;s/fy: .*/fy: 700.0/;s/cx: .*/cx: 320.0/;s/cy: .*/cy: 200.0/;s/select_every_k_frame: 5/select_every_k_frame: 2/' "$lic/src/Gaussian-LIC/config/r3live.yaml" > "$out/config.yaml"
    "$loader" --inhibit-rpath '' --library-path "$libs" ./lic "$data" "$out/config.yaml" "$out/map" "$lp"
else
    exit 2
fi
test -s "$out/map/point_cloud.ply"
echo "Saved $out/map/point_cloud.ply"
