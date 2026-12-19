#!/usr/bin/env bash
# Exercise selection and file handling in an isolated tree without downloading weights.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp"/{models,benchmarks,scripts,build/bin,.venv/bin}
cp benchmarks/{speed-quant,run}.sh "$tmp/benchmarks/"
cd "$tmp"
export PATH="$tmp/build/bin:$PATH"
unset PORT
cat > .venv/bin/python <<'EOF'
#!/usr/bin/env bash
case "$1" in
    scripts/check.py) test -s "$2" ;;
    scripts/download.py) echo download >> history ;;
    llama.cpp/convert_hf_to_gguf.py) echo reference > "${!#}" ;;
    *) exit 1 ;;
esac
EOF
cat > build/bin/llama-quantize <<'EOF'
#!/usr/bin/env bash
set -eu
test -s "${@: -4:1}"
echo "$*" > "${@: -3:1}"
EOF
printf '#!/bin/sh\necho 999999999999\n' > build/bin/df
printf '#!/bin/sh\nexit 0\n' > build/bin/curl
printf '#!/bin/sh\necho "$@"\n' > build/bin/taskset
printf '#!/bin/sh\necho "$MODEL"\nexec sleep 30\n' > scripts/serve.sh
touch benchmarks/test.py
chmod +x .venv/bin/python build/bin/* scripts/serve.sh

benchmarks/speed-quant.sh mixed
grep -q 'ffn_(up|down)_exps=q4_0' models/speed-mixed.gguf
grep -q 'ssm_|attn_|shexp=q8_0' models/speed-mixed.gguf
test ! -e models/speed-q40.gguf
mv models/speed-bf16.gguf models/cascade-3-bf16.gguf
benchmarks/speed-quant.sh
test models/speed-bf16.gguf -ef models/cascade-3-bf16.gguf
test -s models/speed-q40.gguf
test "$(wc -l < history)" -eq 1
echo changed >> models/speed-mixed.gguf
if benchmarks/speed-quant.sh mixed >/dev/null 2>&1; then exit 1; fi
for selected in models/cascade-3-Q4_K_M.gguf models/speed-mixed.gguf; do
    if [[ $selected == *mixed* ]]; then
        MODEL="$selected" benchmarks/run.sh
    else
        env -u MODEL benchmarks/run.sh
    fi
    grep -Fxq "$selected" results/server-8192.log
    grep -Fxq "$selected" results/server-32768.log
    grep -Fq -- "-m $selected " results/bench.json
done
echo "Workflow checks passed"
