#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
args=()
if [[ ${LOW_MEMORY:-0} == 1 ]]; then args+=(--no-repack); fi
exec taskset -c 6-17 build/bin/llama-server -m "${MODEL:-models/cascade-3-Q4_K_M.gguf}" \
    -ngl 0 -t 12 -tb 12 -c "${CONTEXT:-8192}" -np 1 --jinja \
    --host 127.0.0.1 --port "${PORT:-8093}" "${args[@]}"
