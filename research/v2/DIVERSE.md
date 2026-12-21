# Cascade routing with diverse calibration text

The [32 original samples](diverse.txt) cover nine natural languages, numerical reasoning, conversation, poetry, source code, tabular data and structured logs. Each physical line is a record. The loader expands literal backslash-n escapes and groups four records per history. No normalized 12-word span overlaps the original synthetic set or either evaluation file. That test is less informative for languages without word separators.

Across eight histories and 973 tokens per model, the probe recorded six selections per token in each of 23 traced layers. Counts below refer to the 2,944 possible layer and expert combinations. The matched control truncates the first eight original route traces to the same prefix length per history. Each comparison has 134,274 selections per model.

| Calibration set | V1 unseen | V2b unseen |
|---|---:|---:|
| Original matched prefixes | 283 | 274 |
| Diverse | 14 | 11 |
| Original full 4,936 tokens | 140 | 141 |
| Full plus diverse | 7 | 9 |

The combined set still leaves 49 combinations below five selections on each model. Coverage supports adding these samples to the next importance-matrix experiment. Quantization quality on held-out text remains untested with this mix. Peak sampled temperature was 57.9 °C.

With the original route probe built and H and V1 exported, run from the repository root under the lab controls. Use a fresh output directory for new data. Keep the original route logs for comparison.

```bash
python3 research/v2/diverse.py "$V1/results/kld/corpus" results/v2/diverse
bash research/v2/diverse.sh
python3 research/v2/diverse_report.py
```

See the [corpus hashes](diverse-check.json) and [measured coverage](diverse-results.json).
