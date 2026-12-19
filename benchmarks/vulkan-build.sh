#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git -C llama.cpp rev-parse HEAD) == 59b716523f1ba73be12a9f0f51eb4c072b7fa523 ]]
cmake -S llama.cpp -B build/vulkan -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF "$@"
cmake --build build/vulkan --target llama-server -j6
