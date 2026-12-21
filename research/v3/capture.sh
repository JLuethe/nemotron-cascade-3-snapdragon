#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=results/v3
mkdir -p "$d"
run(){ python3 "$H/scripts/guard.py" --stop-c 68 --seconds 110 --growth-gib 1 -- taskset -c 0-1 "$@"; }
if [[ $1 == build ]];then
    run c++ -O2 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" research/v3/capture.cpp -L"$V1/build/bin" -Wl,-rpath,"$V1/build/bin" -lllama -lggml-base -lggml -o "$d/probe"
    shift
fi
for i in "$@";do
    f=$d/$i
    test ! -e "$f.err"
    python3 -c 'import sys;print(open("research/v3/conversations.txt").read().strip().split("\n---\n")[int(sys.argv[1])])' "$i" >"$f.txt"
    run "$d/probe" models/v2b.gguf "$f.txt" "$f.bin" >"$f.log" 2>"$f.err" || { tail -6 "$f.err"; exit 1; }
    for stage in up act ids; do test "$(grep -c "^$stage " "$f.log")" = 23; done
    grep '^loss ' "$f.log"
    tail -1 "$f.err"
    touch "$f.ok"
    sleep 5
done
