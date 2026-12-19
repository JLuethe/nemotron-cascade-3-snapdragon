#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
export MODEL="${MODEL:-models/cascade-3-Q4_K_M.gguf}"
export PORT
PORT=$(python3 -c 'import os,socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1",int(os.getenv("PORT","0"))))
    print(sock.getsockname()[1])')
for ctx in 8192 32768; do
    CONTEXT=$ctx scripts/serve.sh > "results/server-$ctx.log" 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    ready=0
    for _ in {1..180}; do
        kill -0 "$pid"
        if curl -fs "http://127.0.0.1:$PORT/health" >/dev/null; then ready=1; break; fi
        sleep 1
    done
    kill -0 "$pid"
    (( ready )) || { echo "Server readiness timed out" >&2; exit 1; }
    python3 benchmarks/test.py > "results/chat-$ctx.jsonl"
    kill "$pid"
    wait "$pid" || true
    trap - EXIT
done
taskset -c 6-17 build/bin/llama-bench -m "$MODEL" -ngl 0 -t 12 -p 512 -n 128 -r 5 -o json > results/bench.json
