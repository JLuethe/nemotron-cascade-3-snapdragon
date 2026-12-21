#!/usr/bin/env bash
set -euo pipefail
: "${H:?}" "${V1:?}"
export OPENBLAS_NUM_THREADS=1
run() {
    file=results/v2/$1.guard
    shift
    test ! -e "$file"
    python3 "$H/scripts/guard.py" --seconds 7200 --growth-gib 1 --stop-c 75 -- taskset -c 0-3 \
        "$V1/.venv/bin/python" "$@" >"$file" 2>&1 || { tail -8 "$file"; exit 1; }
    tail -2 "$file"
    sleep 25
}
for step in "$@"; do
    case "$step" in
        build) run v2a-build research/v2/ram_candidate.py ;;
        code|wiki) run "v2a-$step-40" research/v2/paired_kld.py "$V1/results/kld" "$V1/models/speed-mixed.gguf" v2a "$step" --chunks 40 ;;
        *) exit 2 ;;
    esac
done
