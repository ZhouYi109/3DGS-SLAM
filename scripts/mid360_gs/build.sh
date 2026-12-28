#!/bin/bash
set -e
source "$HOME/remotecode-bit/slam-deploy/mid360_gs/env.sh"
flags=(-std=c++17 -msse4.2 -O1 -fmax-errors=3 -I"$inc" -I"$inc/eigen3" -I"$inc/opencv4" -I"$inc/pcl-1.12" -I"$inc/x86_64-linux-gnu")
link=(-Wl,--allow-shlib-undefined -L"$l" -L"$lm" -L"$d/libtorch/lib" -L"$e/lib" -L"$d/sophbuild" -lopencv_core -lopencv_imgcodecs -lopencv_imgproc -lglog -lpthread)
if [[ $1 == lm ]]; then
    "$cc" "${flags[@]}" -I"$r/lightning-lm/src" -I"$r/lightning-lm/thirdparty" -c lm.cc -o lm.o
    "$cc" lm.o -o lm -Wl,--no-as-needed -L"$lm" -llightning.gs3d "${link[@]}" -lfmt -lyaml-cpp -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda
else
    src=$lic/src/Gaussian-LIC/src
    flags+=(-I"$inc/python3.10" -I"$e/targets/x86_64-linux/include/cccl" -O0)
    link+=(-lpython3.10 -lroslib)
    objs=$lic/build/Gaussian-LIC/CMakeFiles/gs_mapping.dir/src
    executable=lic
    replacements=()
    exclude=(-name mapping.cpp.o)
    if [[ $1 == lic-spnet ]]; then
        executable=lic-spnet
        overlay=$dir/lic-spnet-build
        mkdir -p "$overlay"
        cp "$src/gaussian.cpp" "$src/gaussian.h" "$overlay/"
        patch --batch --fuzz=0 -l -d "$overlay" -p1 < lic_spnet.patch
        flags+=(-I"$overlay")
        "$cc" "${flags[@]}" -I"$src" -I"$d/libtorch/include" -I"$d/libtorch/include/torch/csrc/api/include" -I"$e/targets/x86_64-linux/include" -DUSE_TENSORRT_DEPTH_COMPLETION=0 -c "$overlay/gaussian.cpp" -o "$overlay/gaussian.o"
        replacements+=("$overlay/gaussian.o")
        exclude+=(-o -name gaussian.cpp.o)
    fi
    sed -n '/^void mapping(/,/^}/p' "$src/mapping.cpp" |
        sed 's/^    evaluateVisualQuality(/    if (!std::getenv("MID360_SKIP_NATIVE_EVAL")) evaluateVisualQuality(/' > official_mapping.inc
    "$cc" "${flags[@]}" -I"$src" -I"$d/libtorch/include" -I"$d/libtorch/include/torch/csrc/api/include" -I"$e/targets/x86_64-linux/include" -DUSE_TENSORRT_DEPTH_COMPLETION=0 -c lic.cc -o "$executable.o"
    mapfile -d '' objects < <(find "$objs" -name '*.o' ! \( "${exclude[@]}" \) -print0)
    "$cc" "$executable.o" "${objects[@]}" "${replacements[@]}" -o "$executable" "${link[@]}" -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart -lcv_bridge -lyaml-cpp -lroscpp -lroscpp_serialization -lrostime -lrosconsole -lpcl_common -lboost_system -lboost_thread -ltf_conversions -leigen_conversions -lgomp
fi
