#!/usr/bin/env bash
set -euo pipefail
: "${H:?}" "${V1:?}"
d=results/v2/calibrated
mkdir "$d"
python3 research/v2/diverse.py "$V1/results/kld/corpus" results/v2/diverse | cmp - research/v2/diverse-check.json
PYTHONPATH=research/v2 python3 - <<'PY'
from pathlib import Path
from splits import generate
base=Path('results/v2')
# Front-load the diverse records. Add one control window to fill the last chunk.
parts=[(base/'diverse'/f'{i:02}.txt').read_text() for i in range(8)]
parts.extend(generate())
parts.append(parts[0])
(base/'calibrated/train.txt').write_text('\n\n'.join(parts)+'\n')
PY
python3 "$H/scripts/guard.py" --stop-c 75 --seconds 1800 --growth-gib 1 -- taskset -c 0-3 \
    "$V1/build/bin/llama-imatrix" -m models/v2b.gguf -ngl 0 -t 4 -tb 4 -nr \
    -c 256 -b 256 -ub 256 --no-ppl -f "$d/train.txt" -o "$d/importance.gguf" \
    --output-frequency 4 >"$d/train.log" 2>&1 || { tail "$d/train.log"; exit 1; }
test -s "$d/importance.gguf"
tail -5 "$d/train.log"
