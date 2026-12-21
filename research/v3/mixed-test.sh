#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
ulimit -f 32768
d=results/v3
run(){ python3 "$H/scripts/guard.py" --stop-c 68 --seconds 220 --growth-gib 0 -- taskset -c 0-1 "$@"; }
test "$(df -B1 --output=avail .|tail -1)" -gt $((20*1024**3+256*1024**2))
run python3 research/v3/build-mixed.py
LD_LIBRARY_PATH="$PWD/$d/mixed" ldd "$d/eval" |grep -F "$PWD/$d/mixed/libggml-cpu.so.1"
test ! -e "$d/mixed.err"
run env CASCADE_MIXED=1 LD_LIBRARY_PATH="$PWD/$d/mixed" "$d/eval" models/v2b.gguf >"$d/mixed.log" 2>"$d/mixed.err" || { tail -6 "$d/mixed.err"; exit 1; }
grep -E '^mixed routed [1-9][0-9]* native [1-9]' "$d/mixed.err"
tail -1 "$d/mixed.err"
touch "$d/mixed.ok"
