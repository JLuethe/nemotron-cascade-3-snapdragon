#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
ulimit -f 32768
d=results/v3
test "$(df -B1 --output=avail .|tail -1)" -gt $((20*1024**3+256*1024**2))
run(){ python3 "$H/scripts/guard.py" --stop-c 68 --seconds 220 --growth-gib 0 -- taskset -c 0-1 "$@"; }
run "$V1/.venv/bin/python" research/v3/verify-mixed.py
test ! -e "$d/recovery.err"
run env CASCADE_MIXED=1 LD_LIBRARY_PATH="$PWD/$d/recovery" "$d/eval" models/v2b.gguf >"$d/recovery.log" 2>"$d/recovery.err" || { tail -4 "$d/recovery.err"; exit 1; }
grep -E '^mixed routed [1-9][0-9]* native [1-9]' "$d/recovery.err"
tail -1 "$d/recovery.err"
touch "$d/recovery.ok"
PYTHONPATH=research/v3 python3 - <<'PY'
from summary import evaluate
a,b=evaluate('v3'),evaluate('recovery')
print(a['ppl'],b['ppl'])
assert a['answers']==b['answers'] and max(abs(x-y) for x,y in zip(a['loss_by_case'],b['loss_by_case']))<1e-5
PY
