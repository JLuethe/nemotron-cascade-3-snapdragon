# V2a calibration and held-out evaluation

**V2a improved fidelity on Python. Keep V2b available for prose.** The calibrated model reduced mean KL against BF16 by 20.4% on the complete Python evaluation. It also reduced perplexity. The matched WikiText prefix shows a trade-off. V2a assigned higher probability to the observed text, while its distributions moved further from BF16.

| Corpus | Model | Predictions | Mean KL ↓ | BF16 top-token agreement ↑ | Perplexity ↓ |
|---|---|---:|---:|---:|---:|
| Python | V2b | 10,200 | 0.030337 | 95.147% | 3.069527 |
| Python | V2a | 10,200 | 0.024138 | 95.373% | 3.057375 |
| WikiText first 18 chunks | V2b | 4,590 | 0.05286 | 90.261% | 10.3073 |
| WikiText first 18 chunks | V2a | 4,590 | 0.05586 | 89.891% | 10.1077 |

The comparison uses archived V2b measurements. Python mean KL decreased in seven of eight consecutive five-chunk groups, with the direction unchanged after accounting for log rounding. The 99th percentile fell from 0.329937 to 0.285314. Differences in winner agreement are small. No test here isolates the contribution of diverse records from the effect of using calibration at all.

**WikiText is incomplete.** After Python finished, the first preflight declined to start at 60.6 °C. WikiText subsequently started at 46.3 °C. The guard terminated it at 75.2 °C after 18 of 40 chunks. No retry. The table uses the rounded cumulative statistics at chunk 18 for both models. The other 22 chunks and full-run tail statistics remain unmeasured for V2a. A future supervised run should reduce the sustained CPU load and repeat both controls under matched settings.

[Candidate receipt, matched prefix and Python metrics](evidence/v2a-calibrated.json) · [Original V2b comparison](DECISION.md)

## Build checks

The 18,898,091,648-byte candidate passed all 401 tensor checks. The quantizer loaded 185 matrix entries. Only output and token embeddings lacked entries. All routed tensors were present. Sampled peaks were 51.2 °C for calibration, 71.4 °C for rebuilding and 65.5 °C for Python. The local results/v2/calibrated/location file records the volatile model path. No weights are published.

## Method

The [diverse examples](DIVERSE.md) precede all 128 original synthetic records. A copy of the first diverse window supplies padding for the last chunk. The pinned imatrix tool used V2b activations and 23 contiguous 256-token chunks. Chunk boundaries differ from the independent routing study. Training examples are separate from the two evaluation corpora. The overlap check covers normalized 12-word passages.

The [saved matrix audit](evidence/v2a-matrix.json) found matching up and down counts and 812,544 selections. Five of 2,944 layer and expert combinations had zero observations. The 59b7165 quantizer substitutes uniform importance for zero counts. Coverage alone cannot establish an improvement in model quality.

The converter starts from the local BF16 reference. It targets the V2b allocation of 46 IQ4_NL routed tensors, 118 Q8_0 and 237 F32 tensors. The build checks the source and calibration model hashes, tensor shapes, tokenizer fields, alignment and the complete output type map. The SSD cannot accommodate a second candidate while keeping the reserve, so the evaluator reads a private RAM-backed file. It is volatile. The conversion recipe and checksums stay on disk.

The full protocol for each corpus uses cores 0–3, four threads, a 512-token batch, no repacking and 40 held-out chunks. The last 255 predictions in each chunk are scored against immutable BF16 references. KL and top-token agreement measure fidelity to BF16. Perplexity measures next-token fit to held-out text. None of these tests measure instruction following.

## Reproduction

Use the V2b workspace, the pinned V1 environment with llama-imatrix built, the original held-out references and a fresh calibrated output directory. Export H for the HexEngine lab and V1 for the original Cascade tree. Run from the V2 repository root. The scripts require the normal power, sensor, free-space and temperature controls. Allow sufficient RAM for the candidate plus the evaluator.

```bash
bash research/v2/calibrate.sh
PYTHONPATH=llama.cpp/gguf-py "$V1/.venv/bin/python" research/v2/matrix_report.py
bash research/v2/measure-calibrated.sh build code wiki
python3 research/v2/calibrated_report.py
```

For the archived thermal stop, use `python3 research/v2/calibrated_report.py --partial-wiki` to compare only completed rows without launching another inference job.

Each phase refuses to overwrite its log or candidate. After interruption, inspect the guard log and receipt before selecting remaining stages. A lost RAM file requires a new isolated build and checksum verification. Never resume an incomplete model as if conversion had finished.
