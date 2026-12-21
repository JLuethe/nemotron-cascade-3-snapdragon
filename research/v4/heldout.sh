#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
[[ $d = /* && -s results/v4/probe/libggml-cpu.so.1 && -s models/v2b.gguf ]]
test "$(stat -c %s results/v3/mixed/weights.bin)" = 459604992
mkdir "$d"
b=$V1/build/bin
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" "$2" 1 "$3" taskset -c 0-1 uclampset -m 0 -M 340 "${@:4}"; }
run source 2 30 python3 research/v4/loss-probe.py "$d/heldout.cpp"
run build 2 45 c++ -std=c++17 -O2 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/heldout.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$d/probe"
run measure 25 600 env LD_LIBRARY_PATH="$PWD/results/v4/probe:$b" CASCADE_MIXED=1 "$d/probe" models/v2b.gguf
grep -E '^mixed routed [1-9]' "$d/measure/log"
run summary 2 30 python3 research/v4/heldout.py "$d/measure/out"
cat "$d/summary/out"
