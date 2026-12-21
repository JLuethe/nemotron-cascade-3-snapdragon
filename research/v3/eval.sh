#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=results/v3
run(){ python3 "$H/scripts/guard.py" --stop-c 68 --seconds 220 --growth-gib 1 -- taskset -c 0-1 "$@"; }
if [[ $1 == build ]]; then
    run c++ -O2 -Wall -Wextra -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" research/v3/eval.cpp -L"$V1/build/bin" -Wl,-rpath,"$V1/build/bin" -lllama -lggml-base -lggml -o "$d/eval"
    shift
fi
for id in "$@";do
    case "$id" in
        v1) model="$V1/models/speed-mixed.gguf";;
        v2a) model=$(cat results/v2/calibrated/location);;
        v2b|v3) model="models/$id.gguf";;
        *) exit 2;;
    esac
    test -f "$model" && test ! -e "$d/$id.err" || exit 2
    run "$d/eval" "$model" >"$d/$id.log" 2>"$d/$id.err" || { tail -4 "$d/$id.err"; exit 1; }
    grep '^rss ' "$d/$id.log"
    test "$(grep -c '^nll ' "$d/$id.log")" = 4
    test "$(grep -c '^answer ' "$d/$id.log")" = 4
    tail -1 "$d/$id.err"
    touch "$d/$id.ok"
    sleep 6
done
