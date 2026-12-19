#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/speed
mkdir -p "$out"
cmake -S llama.cpp -B "$out/arm" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
    -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+bf16+nosve -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$out/arm" --target llama-server -j12
