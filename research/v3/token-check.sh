#!/usr/bin/env bash
# Two CPU-only fixture processes. No full Cascade model is started here.
set -euo pipefail
d=$(realpath -m "${1:?fresh private directory}")
m=${M:?local small control model}
test "$(stat -Lc %s "$m")" -lt 1073741824
test "$(git -C "$V1/llama.cpp" rev-parse HEAD)" = 59b716523f1ba73be12a9f0f51eb4c072b7fa523
mkdir -m 700 "$d"
b=$V1/build/bin
run(){
    local dest=$1
    shift
    bash "$H/scripts/isolated-run.sh" "$d/$dest" 4 1 90 taskset -c 0-1 uclampset -m 0 -M 380 "$@"
}
run build c++ -O2 -Wall -Wextra -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" \
    research/v3/eval.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml-base -lggml -o "$d/eval"
for case in first second; do
    run "$case" env -i PATH=/usr/bin LC_ALL=C LD_LIBRARY_PATH="$b" CASCADE_TOKEN_FILE="$d/$case/tokens" \
        bash -ec 'sha256sum "$1" "$2" "$LD_LIBRARY_PATH"/lib{llama,ggml,ggml-base,ggml-cpu}.so > "$3/identity"; exec "$1" "$2"' _ "$d/eval" "$m" "$d/$case"
done
run compare python3 research/v3/token-check.py "$d/first" "$d/second"
cat "$d/compare/out"
