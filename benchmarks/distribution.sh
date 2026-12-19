#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/speed
mkdir -p "$out"
cmake --build build --target llama-perplexity -j3
git show ad9d987:benchmarks/extended.py > "$out/input.py"
for m in cascade-3-Q4_K_M speed-q40 speed-mixed; do
    opts=()
    if [[ $m != cascade-3-Q4_K_M ]]; then opts+=(--kl-divergence); fi
    echo "Checking $m"
    timeout 600 taskset -c 6-17 build/bin/llama-perplexity -ngl 0 -m models/$m.gguf -t 12 -tb 12 -c 512 -b 512 -ub 512 -f "$out/input.py" --chunks 3 --check-tensors --kl-divergence-base "$out/reference.kld" "${opts[@]}" >"$out/$m.ppl" 2>&1
done
