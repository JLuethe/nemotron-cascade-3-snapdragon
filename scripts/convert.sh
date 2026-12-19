#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results models
exec 9>results/convert.lock
flock -n 9 || exit 1
export PYTHONPATH="$PWD/llama.cpp/gguf-py"
export OMP_NUM_THREADS=12
bf=models/cascade-3-bf16.gguf
q=models/cascade-3-Q4_K_M.gguf
check() { .venv/bin/python scripts/check.py "$1"; }
space() {
    if (( $(df -B1 --output=avail models | tail -1) < ($1 + 20)*1073741824 )); then
        echo "Insufficient free space for next stage" >&2
        exit 1
    fi
}
if [[ ! -e $q ]]; then
    if [[ ! -e $bf ]]; then
        .venv/bin/python scripts/download.py
        space 65
        .venv/bin/python llama.cpp/convert_hf_to_gguf.py models/source --outtype bf16 --outfile "$bf.partial.gguf"
        check "$bf.partial.gguf"
        mv "$bf.partial.gguf" "$bf"
    fi
    check "$bf"
    space 32
    build/bin/llama-quantize "$bf" "$q.partial.gguf" Q4_K_M 12
    check "$q.partial.gguf"
    mv "$q.partial.gguf" "$q"
fi
check "$q"
if [[ -f $q.sha256 ]]; then
    sha256sum -c "$q.sha256"
else
    sha256sum "$q" > "$q.sha256.tmp"
    mv "$q.sha256.tmp" "$q.sha256"
fi
echo "Conversion verified"
