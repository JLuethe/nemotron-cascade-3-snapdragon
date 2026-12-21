#!/usr/bin/env bash
# One guarded model at a time. Stop on interrupted or unverified samples.
set -euo pipefail
ulimit -c 0
: "${H:?HexEngine lab checkout}" "${V1:?V1 checkout}"
d=results/v2/diverse
guard="$H/scripts/guard.py"
for i in {00..07}; do
    order=(v1 v2b)
    if (( 10#$i % 2 )); then order=(v2b v1); fi
    for variant in "${order[@]}"; do
        name=$variant-$i
        base=$d/$name
        if [[ -f $base.ok ]]; then continue; fi
        test ! -e "$base.err"
        model=models/v2b.gguf
        if [[ $variant == v1 ]]; then model="$V1/models/speed-mixed.gguf"; fi
        python3 "$guard" --stop-c 75 --seconds 90 --growth-gib 1 -- taskset -c 0-3 results/v2/routes/probe "$model" "$d/$i.txt" \
            "$base.bin" --routes-only >"$base.log" 2>"$base.err" || { tail -4 "$base.err"; exit 1; }
        sleep 2
        python3 "$guard" --metadata-only --seconds 30 --growth-gib 0 -- env PYTHONPATH=research/v2 python3 -c 'import routes,sys; routes.load(routes.Path(sys.argv[1]), sys.argv[2])' "$d" "$name"
        touch "$base.ok"
    done
done
