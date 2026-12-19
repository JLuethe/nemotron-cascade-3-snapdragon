#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
(( $# <= 1 )) || exit 2
case "${1:-all}" in
    all|mixed) ;;
    *) echo "Usage: $0 [all|mixed]" >&2; exit 2 ;;
esac
mkdir -p results models
exec 9>results/convert.lock
flock -n 9 || exit 1
export PYTHONPATH="$PWD/llama.cpp/gguf-py" OMP_NUM_THREADS=12
bf=models/speed-bf16.gguf
py=.venv/bin/python
space() { (( $(df --output=avail -B1 models | tail -1) > ($1+20)*1073741824 )); }
prepare_reference() {
    if [[ ! -e $bf && -f models/cascade-3-bf16.gguf ]]; then
        "$py" scripts/check.py models/cascade-3-bf16.gguf
        ln models/cascade-3-bf16.gguf "$bf"
    fi
    if [[ ! -f $bf ]]; then
        "$py" scripts/download.py
        space 63
        "$py" llama.cpp/convert_hf_to_gguf.py models/source --outtype bf16 --outfile "$bf.partial.gguf"
        "$py" scripts/check.py "$bf.partial.gguf"
        mv "$bf.partial.gguf" "$bf"
    fi
}
quant() {
    local file=models/speed-$1.gguf
    shift
    if [[ ! -e $file ]]; then
        prepare_reference
        space 24
        build/bin/llama-quantize "$@" "$bf" "$file.partial.gguf" Q4_0 12
        "$py" scripts/check.py "$file.partial.gguf"
        mv "$file.partial.gguf" "$file"
    fi
    "$py" scripts/check.py "$file"
    if [[ -f $file.sha256 ]]; then
        sha256sum -c "$file.sha256"
    else
        sha256sum "$file" > "$file.sha256.tmp"
        mv "$file.sha256.tmp" "$file.sha256"
    fi
}
if [[ ${1:-all} == all ]]; then quant q40; fi
quant mixed --tensor-type 'ffn_(up|down)_exps=q4_0' --tensor-type 'ssm_|attn_|shexp=q8_0' --output-tensor-type q8_0 --token-embedding-type q8_0
