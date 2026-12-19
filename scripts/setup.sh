#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results models
revision=59b716523f1ba73be12a9f0f51eb4c072b7fa523
if [[ ! -d llama.cpp ]]; then
    git init llama.cpp
    git -C llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C llama.cpp fetch --depth 1 origin "$revision"
    git -C llama.cpp checkout --detach "$revision"
fi
[[ $(git -C llama.cpp rev-parse HEAD) == "$revision" ]] || exit 1
uv venv --allow-existing --python 3.12
uv pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build --target llama-quantize llama-server llama-bench llama-perplexity -j12
