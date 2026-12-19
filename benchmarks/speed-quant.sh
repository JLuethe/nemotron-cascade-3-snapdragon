#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/llama.cpp/gguf-py" OMP_NUM_THREADS=12
bf=models/speed-bf16.gguf
py=.venv/bin/python
space() { (( $(df --output=avail -B1 models | tail -1) > ($1+20)*1073741824 )); }
if [[ ! -f $bf ]]; then
    "$py" scripts/download.py
    space 63
    "$py" llama.cpp/convert_hf_to_gguf.py models/source --outtype bf16 --outfile "$bf.partial.gguf"
    "$py" scripts/check.py "$bf.partial.gguf"
    mv "$bf.partial.gguf" "$bf"
fi
quant() {
    local file=models/speed-$1.gguf
    shift
    if [[ ! -e $file ]]; then
        space 24
        build/bin/llama-quantize "$@" "$bf" "$file.partial.gguf" Q4_0 12
        "$py" scripts/check.py "$file.partial.gguf"
        mv "$file.partial.gguf" "$file"
    fi
    sha256sum "$file" > "$file.sha256"
}
quant q40
quant mixed --tensor-type 'ffn_(up|down)_exps=q4_0' --tensor-type 'ssm_|attn_|shexp=q8_0' --output-tensor-type q8_0 --token-embedding-type q8_0
