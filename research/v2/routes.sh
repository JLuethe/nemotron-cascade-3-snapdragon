#!/usr/bin/env bash
# One guarded model at a time. Stop on interrupted or unverified samples.
set -euo pipefail
ulimit -c 0
: "${H:?HexEngine lab checkout}" "${V1:?V1 checkout}"
d=results/v2/routes
guard="$H/scripts/guard.py"
for i in {00..31}; do
    order=(v1 v2b)
    if (( 10#$i % 2 )); then order=(v2b v1); fi
    for variant in "${order[@]}"; do
        name=$variant-$i
        base=$d/$name
        if [[ -f $base.ok ]]; then continue; fi
        test ! -e "$base.err"
        model=models/v2b.gguf
        if [[ $variant == v1 ]]; then model="$V1/models/speed-mixed.gguf"; fi
        python3 "$guard" --seconds 90 --growth-gib 1 -- taskset -c 0-3 "$d/probe" "$model" "$d/$i.txt" \
            "$base.bin" --routes-only >"$base.log" 2>"$base.err" || { tail -4 "$base.err"; exit 1; }
        sleep 3
        python3 "$guard" --metadata-only --seconds 30 --growth-gib 0 -- python3 research/v2/routes.py "$d" --check "$name"
        touch "$base.ok"
    done
done
