#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
mkdir -p results/v4
run(){ python3 "$H/scripts/guard.py" --stop-c 65 --seconds 260 --growth-gib 0 -- taskset -c 0-1 "$@"; }
py=$V1/.venv/bin/python
case "$1" in
 score)
    run "$py" research/v4/covariance.py >results/v4/domain.tmp
    test "$(wc -l <results/v4/domain.tmp)" = 1073
    cp results/v4/domain.tmp research/v4/domain.csv
    ;;
 select) python3 research/v4/choose.py >results/v4/selection.tmp && cp results/v4/selection.tmp research/v4/selection.json;;
 build)
    test "$(df -B1 --output=avail .|tail -1)" -gt $((20*1024**3+720*1024**2))
    run "$py" research/v4/bundle.py
    run python3 research/v3/build-mixed.py --v4;;
 eval)
    d=results/v4/module
    test ! -e results/v3/v4.err
    LD_LIBRARY_PATH="$PWD/$d" ldd results/v3/eval |grep -F "$PWD/$d/libggml-cpu.so.1"
    run env CASCADE_MIXED=1 LD_LIBRARY_PATH="$PWD/$d" results/v3/eval models/v4-private/base.data >results/v3/v4.log 2>results/v3/v4.err || { tail -4 results/v3/v4.err;exit 1; }
    grep -E '^mixed routed [1-9]' results/v3/v4.err
    touch results/v3/v4.ok
    PYTHONPATH=research/v3 python3 -c 'from summary import *;print(json.dumps(evaluate("v4"),indent=2))' >research/v4/eval.json;;
 *) exit 2;;
esac
