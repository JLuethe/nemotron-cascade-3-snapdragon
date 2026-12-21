# Cascade 3 V2 experiments on Snapdragon

**[Calibrated V2a results](CALIBRATED.md)** Python mean KL improved 20.4% versus V2b. WikiText stopped at 18 of 40 chunks.

**[Full paired evaluation](DECISION.md)** V2b reduced mean KL on prose by 35.1% at the same file size. The code comparison was effectively tied. Keep V1 for general use.

**Status** V2b passed build and tensor checks on the X2. The activation study is complete. [V1](../../README.md) remains available. The goal is to see if the expert format that improved WikiText fidelity on another machine also improves Python predictions without a large cost in CPU inference time.

## Credit and starting point

[Dino Vitale (@cha0tik), December 19 conversion report](https://github.com/randomchaos7800-hub/inference-research/blob/master/gtx1080ti-nvdriver/cascade3-quant-v2-20261219/README.md) tested our published V1 file against his own BF16 logits. He measured WikiText-2 mean KL of 0.0901, close to [our 0.0892](../../QUALITY.md). With the same allocation of precision across the model, he changed the 46 routed expert tensors from Q4_0 to IQ4_NL. Both use 32-weight blocks and a scale for each block. IQ4_NL uses a nonlinear lookup table with finer steps near zero.

His uncalibrated version reached 0.0590 and the calibrated one reached 0.0583. Their ordering is uncertain. His perplexity ratios were 1.0189 and 1.0066 respectively, compared with 1.0076 for our file. Track both metrics. His BF16 conversion and llama.cpp version differed from ours. [His logs](https://github.com/randomchaos7800-hub/inference-research/tree/master/gtx1080ti-nvdriver/cascade3-quant-v2-20261219/logs) cover CPU fidelity on prose. The next question is whether these results transfer to code and interactive use.

## Candidate order

We preserve Dino's V2a and V2b labels. Start with V2b because it can be tested without calibration. V2c and V2d are additional local controls. For every row, the 118 shared quantized tensors remain Q8_0 and 237 small tensors remain FP32.

| Candidate | Routed up | Routed down | Importance matrix | Purpose |
|---|---|---|---|---|
| V1 | Q4_0 | Q4_0 | No | Published control |
| V2b | IQ4_NL | IQ4_NL | No | Isolate nonlinear expert weights |
| V2a | IQ4_NL | IQ4_NL | Yes | Compare with V2b to isolate calibration |
| V2c | IQ4_NL | Q5_0 | No | Test whether more bits on down projections help |
| V2d | Q5_0 | Q5_0 | No | Higher storage control |

A 256-weight format such as Q6_K still fails on 1,856 and 2,688. The Q5_0 controls use 32-weight blocks. The 46 routed tensors contain 29,374,808,064 weights, so one extra bit per routed weight adds about 3.42 GiB. V2c should cost about half that increment.

## Backend audit

Source inspection at [llama.cpp 59b7165](https://github.com/ggml-org/llama.cpp/tree/59b716523f1ba73be12a9f0f51eb4c072b7fa523). No device was probed or benchmarked for this audit.

| Backend | What the pinned source shows | What remains to check |
|---|---|---|
| ARM CPU | [NEON dot product and lookup](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/arch/arm/quants.c#L4429-L4475) and [4×4 repacking on NEON with dot product](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/repack.cpp#L5086-L5097) | Verify actual expert dispatch and measure prompt and generation separately. This selector does not establish an IQ4_NL I8MM or SME fast path. |
| Adreno OpenCL | [Indexed expert operation](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-opencl/ggml-opencl.cpp#L13116-L13154) accepts Q4_0 but omits IQ4_NL despite ordinary IQ4_NL kernels. | Check the exact driver and revision later. Keep V1 as a GPU control. Confirm device placement before quoting speeds. |
| Hexagon | [Indexed matmul type checks](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-hexagon/htp-kparams.cpp#L1130-L1169) include IQ4_NL with layout and precision constraints. | Require correct arithmetic, native tool calls and placement logs before measuring. |

## Offline preview

Use an independent clone. From its root these two commands need Python 3.11+ only and do not load a model.

```bash
python3 research/v2/lab.py
python3 tests/v2.py
```

## Later execution on the A16

Wait for other GPU, CPU and storage experiments to finish. The lock is local to this checkout and cannot detect unrelated jobs. Use separate build, results and model directories. The commands below are manual. No service or scheduler starts them.

A fresh run needs about 59 GiB for source shards, 59 GiB for BF16, 18 GiB for V2b and 5 GiB for fresh logits, plus the build and working room. Budget 160 GiB free for one fresh candidate or about 225 GiB for all four when V1 already exists elsewhere. Add 18 GiB for a new copy of V1. Check free space first. No step deletes weights.

```bash
scripts/setup.sh
lab() { .venv/bin/python research/v2/lab.py "$@"; }
v1root="$HOME/local-ai/nemotron-cascade-3-snapdragon"
control="$v1root/models/speed-mixed.gguf"
lab prepare --execute
lab build --candidate v2b --execute
```

The launcher checks the pinned llama.cpp revision. Preparation downloads the pinned source with the repository's verified downloader and records the BF16 SHA-256. Build stages a partial GGUF, compares 401 tensor shapes and tokenizer/architecture metadata with BF16, verifies the expert mapping, then records the command, tensor types and hashes in `results/v2/`. Use the [published mixed file](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/main/cascade-3-Q4_0-experts-Q8_0.gguf) for the control. The filename may differ, but its hash must match.

### Fidelity

```bash
lab quality --candidate v2b --v1 "$control" --saved "$v1root/results/kld" --execute
```

The external references are inputs only. Both hashes, headers, corpus hashes, BF16 digest, executable digest and settings must match. A new build path may change the executable hash. If reuse is rejected, inspect the mismatch and run the following to generate both references in this checkout from the local BF16 file. Both models are scored against the same reference in each run.

```bash
lab quality --candidate v2b --v1 "$control" --execute
```

Check `results/kld/summary.md` for two rows per model, Python and WikiText-2 test, each with 40 × 255 scored positions. Report mean and p99 KL, PPL ratio and top-token agreement separately by corpus. Run the same checks for every candidate. Avoid inferring practical task success from KL alone.

### CPU and behavior

```bash
MODEL=models/v2b.gguf benchmarks/run.sh
lab cpu --candidate v2b --v1 "$control" --execute
```

The first command runs smoke tests at 8K and 32K and a synthetic throughput check. Save the smoke logs before testing another model because that script reuses output names. The second runs seven shuffled paired rounds with a fresh native CPU server, 12 threads, CPU IDs 6–17, one warm-up and three timed requests per start. Review `results/repeat/` for exclusions, temperature, frequency, peak memory, prompt rate, first token and decode rate. Require five valid pairs and a full 95% paired interval outside ±3% to call a timing change. The earlier b12973 figures used a different binary.

### Optional calibration and controls

Build llama-imatrix in this checkout only after the first comparison. Use a separate, licensed code and prose corpus. Exclude evaluation tasks, exact prompt text, reference answers, evaluation documents and both KL samples. Prefer plain text to template markers unless parsing is verified. Record corpus provenance, hash, expert coverage, runtime and settings. This tests a fresh calibration recipe and will not reproduce Dino's matrix byte for byte.

```bash
cmake --build build --target llama-imatrix -j 6
sha256sum models/calibration.txt > results/v2/calibration.sha256
build/bin/llama-imatrix -m models/v2-bf16.gguf -f models/calibration.txt -o models/v2-imatrix.gguf --chunks 100 -c 512 -b 2048 -ub 512 -ngl 0 -t 6
lab build --candidate v2a --imatrix models/v2-imatrix.gguf --execute
lab build --candidate v2c --execute
lab build --candidate v2d --execute
```

Run one candidate at a time and change the candidate name in the test commands. For the calibration comparison pair V2a directly against V2b by copying the generated CPU config, changing the first model and name to V2b, and setting the second row's control to that name. Use `benchmarks/repeat.py --require-idle --configs` with that file.

## Agent and long-context evaluation

1. Freeze the [offline replay scenarios and scoring protocol](https://github.com/randomchaos7800-hub/inference-research/tree/master/gtx1080ti-nvdriver/cascade3-quality-20261218) at a recorded commit. Review dependencies and use simulated tools only. Use nine scenarios, two fixed seeds, 24 steps, 8,192 completion tokens per turn, temperature 0.6 and top-p 0.95. Preserve tool-call history. Keep transcripts local. Report completion, malformed calls, loops, tokens, elapsed time and blinded rubric scores separately.
2. Use held-out documents at 8K, 32K and approximately 100K tokens. Record actual input length with the model tokenizer and allocate room for output. At 100K use a 131,072-token slot initially. Ask the same factual and planted-code questions, with target locations near the start, middle and end. Score the two question types separately.
3. Compare thinking enabled with a 4,096-token reasoning budget, unrestricted thinking and thinking disabled at the same total 8,192-token cap. Verify that the server actually enforces the budget and separates reasoning. Record first visible text, finish reason, answer rate, truncations and correctness. Keep sampling and prompt identical within each pair. Test alternative sampling separately.
4. Report failed loads and missing answers. Publish a new experimental download only after checking fidelity, speed, memory and task behavior. Retain V1 and credit the original IQ4_NL experiment.

## Input audit on the A16

The V1 control has 401 tensors. The dry run assigned 237 F32 tensors, 118 Q8_0 tensors and 46 routed weights to unique rules. All 46 routed matrices currently use Q4_0. Use the original BF16 checkpoint for quantization. The V1 file is only a comparison control.

Run `PYTHONPATH=llama.cpp/gguf-py .venv/bin/python research/v2/audit.py "$control"` to print the complete rule map. Add `--candidate models/v2b.gguf` to check tensor names, shapes, encodings and SHA-256 of preserved payloads independently of file offsets. This second check needs both real files.

The build accepts `--quant-threads 2` for a lower concurrency test and reserves 20 GiB beyond each stage's estimate. An interrupted candidate remains under its partial name until inspected. The interruption fixture verifies that the control survives and no valid receipt or final model is produced. The original source manifest totals 58.84 GiB. A fresh run must budget for both the staged source and BF16 copy.

## First source slice and calibration controls

Shard 5 passed its manifest digest check. We took 32 rows in each direction for layer 17, expert 100 from the original BF16 weights and round-tripped them with the CPU reference quantizers. [Measured relative L2 error](first-slice.json) was lower for IQ4_NL at the same byte count as Q4_0. Q5_0 used 22.2% more bytes per block and gave smaller reconstruction error.

| Projection | Q4_0 | IQ4_NL | Q5_0 |
|---|---:|---:|---:|
| Down | 0.08622 | 0.07862 | 0.04292 |
| Up | 0.08651 | 0.07900 | 0.04303 |

This is a narrow conversion test. The included projections use 16 common synthetic vectors. Neither test predicts perplexity or expert routing. To examine every fully downloaded source shard, run `python research/v2/slice_check.py models/source build/bin/libggml-base.so` with NumPy and the pinned CPU library. Each shard contributes the lexicographically first available expert in each direction.

[The split audit](split-check.json) found zero shared normalized 12-word passages between a 128-record synthetic diagnostic and the original evaluation files. Generate the diagnostic locally with `python research/v2/splits.py results/kld/corpus results/v2/diagnostic.txt`. Its purpose is to exercise routing. Calibration coverage remains to be checked before it can justify an importance matrix.

For a matched document-level comparison use `python research/v2/paired_loss.py scores.csv`. Columns are document, model, tokens, mean_nll. Each document must have the same number of scored tokens under v1 and the candidate. The tool weights documents equally, pairs by document ID and reports a 95% percentile interval over 10,000 bootstrap resamples. Only synthetic validation has been performed.

## V1 activation study

All 13 source shards passed the pinned download checks. The probe captured the six selected expert IDs and 1,856 squared ReLU values per selection for the first four synthetic calibration records. A 153-token CPU pass produced 21,114 selections across 23 layers. [Counts and uncovered experts by layer](coverage.json) show 502 of 2,944 layer–expert pairs never selected. This is inadequate coverage for estimating importance across the whole model.

Within each layer we selected the least and most frequently used **observed** expert, breaking ties by ID. The 23 rare experts had a median of one selection each and the 23 frequent ones had a median of 72. For each we used the first 32 down-projection rows from verified BF16 and quantized them with the reference CPU functions. The table gives medians of relative L2 error, first on weights and then after multiplication by the same V1 activations. A projection groups all activations for that expert.

| Subset and test | Q4_0 | IQ4_NL | Q5_0 |
|---|---:|---:|---:|
| Rare weights | 0.08639 | 0.07895 | 0.04297 |
| Frequent weights | 0.08627 | 0.07887 | 0.04297 |
| Rare projections | 0.09080 | 0.08313 | 0.04491 |
| Frequent projections | 0.08566 | 0.08029 | 0.04312 |

IQ4_NL reduced projection error versus Q4_0 on 17 of 23 rare and 22 of 23 frequent examples. Q5_0 had lower medians but takes 22 bytes per block versus 18. The rare group has fewer activation samples, so this cannot isolate a causal effect of routing frequency.

For reproduction, run windows.py with a new directory and --prepare pointing to the V1 corpus directory. The [evaluation prefix hashes](windows.json) identify four independent 240-character prefixes per corpus. Build probe.cpp using C++17 with the pinned llama.cpp headers and CPU-only llama, ggml-base and ggml libraries. Run under the lab guard with two CPU threads and a new output path for each trial. Example payloads from the repository root follow.

```sh
d=results/v2/windows
"$d/probe" "$control" "$d/routing.txt" "$d/act.bin" >"$d/route.log"
python research/v2/routing.py models/source build/bin/libggml-base.so "$d/route.log" "$d/act.bin"
```

For loss only, omit the final binary path. Name logs v1-wiki0.log, v2b-wiki0.log and so on. Run windows.py on the directory after both passes. A full next-token history check precedes the paired bootstrap. Keep activations and per-token predictions out of Git.

## V2b build verification on December 20

All 13 checkpoint files passed their manifest checks. The [new BF16 digest](evidence/reference.json) matched the archived V1 reference. Conversion and download monitoring peaked at 54.8°C. This includes the successful resumed stage. A previous stream reset and a TLS connection reset interrupted the download. The fetcher resumes verified byte ranges and rechecks complete files.

[The build receipt](evidence/v2b.json) records two quantization workers, no importance matrix and the pin. Both V1 and V2b occupy exactly 18,898,091,424 bytes. Of 401 tensors, 46 routed expert weights changed from Q4_0 to IQ4_NL. All 237 F32 and 118 Q8_0 payloads had identical SHA-256 hashes independent of file offsets. [Payload inventory](evidence/v2b-payloads.json)

The guarded build took 606.79 seconds including verification and hashing. Peak temperature was 59.8°C. The separate payload audit took 16.21 seconds and peaked at 52.3°C. These are process wall times. No weights are published here.

## Matched short evaluation

On the original V1 code and WikiText-2 corpora, each model scored the same token histories across four prefixes per corpus, using two CPU threads on cores 0 and 1, repacking disabled. There were 506 next-token predictions per model. The two models differed on 62 winners. These differences alone do not say which is better.

The mean document-level V2b minus V1 loss was −0.00078 nats. The paired bootstrap interval ran from −0.06516 to +0.05268, so the eight documents cannot establish a loss improvement. [Per-document scores](evidence/scores.csv) and [bootstrap result](evidence/report.json) are independent of the saved-logit test.

For timing, run llama-bench on cores 0–3 with four threads, 512 batch and microbatch, flash attention enabled, devices none, zero GPU layers, repack 0, 32 prompt tokens, 16 generated tokens and two repetitions. Use V1, V2b, V2b, V1 launch order. These are warm synthetic benchmarks at depth zero. [Raw samples](evidence/pp32.csv) peaked at 48.2°C across all four launches.

| Mean tokens/s | V1 | V2b | Change |
|---|---:|---:|---:|
| Prompt 32 | 27.905 | 27.714 | −0.68% |
| Generation 16 | 17.352 | 17.132 | −1.26% |

For the first 255 scored positions of the code reference, mean KL was [0.023976 on V1](evidence/v1-code-1.json) and [0.014489 on V2b](evidence/v2b-code-1.json). The stored BF16 distribution used 12 threads and batch 2048. Both comparisons used four threads and batch 512. This is a separate evaluation protocol. The immutable 40-chunk reference remains intact. The pinned reader loads all token IDs before shortening the evaluated chunk count.

See [adaptive expert precision and cache replay](ADAPTIVE.md) for the budgeted allocations and measured trace counts.

[Adaptive V3 and live expert cache](../v3/README.md)
