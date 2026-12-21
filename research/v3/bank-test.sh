#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=results/v3
run(){ python3 "$H/scripts/guard.py" --stop-c 68 --seconds 220 --growth-gib 1 -- taskset -c 0-1 "$@"; }
run python3 research/v3/build-cache.py
LD_LIBRARY_PATH="$PWD/$d/resident" ldd "$d/eval" |grep -F "$PWD/$d/resident/libggml-cpu.so.1"
test ! -e "$d/bank.err"
run env CASCADE_BANK=1 LD_LIBRARY_PATH="$PWD/$d/resident" "$d/eval" models/v3.gguf >"$d/bank.log" 2>"$d/bank.err" || { tail "$d/bank.err"; exit 1; }
test "$(grep -c '^resident ' "$d/bank.err")" = 2
tail -4 "$d/bank.err"
touch "$d/bank.ok"
