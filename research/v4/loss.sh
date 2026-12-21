#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
ulimit -f 16384
d=results/v4
b="$V1/build/bin"
run(){ python3 "$H/scripts/guard.py" --stop-c 65 --growth-gib 0 --seconds 450 -- taskset -c 0-1 "$@"; }
test ! -e "$d/loss.err"
run python3 research/v4/loss-probe.py
run python3 research/v3/build-mixed.py --probe
run c++ -std=c++17 -O2 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/loss.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$d/loss"
run env LD_LIBRARY_PATH="$PWD/$d/probe" CASCADE_MIXED=1 "$d/loss" models/v2b.gguf >"$d/loss.csv" 2>"$d/loss.err" || { tail -4 "$d/loss.err";exit 1; }
grep -E '^mixed routed [1-9]' "$d/loss.err"
test "$(wc -l <"$d/loss.csv")" = 21
cp "$d/loss.csv" research/v4/loss.csv
tail -1 "$d/loss.err"
