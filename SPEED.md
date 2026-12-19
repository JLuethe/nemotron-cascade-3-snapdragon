# Snapdragon CPU experiments

We used Q4_K_M as the control and built two alternatives from BF16. The [mixed conversion](README.md#why-the-first-gguf-was-larger-than-expected) is available alongside the original. Plain Q4_0 remains a local comparison. See [the release checklist](PLAN.md) for reproduction steps and [final results](RESULTS.md) for shuffled trials, failures and limitations.

## Preliminary results

The first sweep reached 83.72 generated tokens/s with a draft cap of 16 on an intentionally repetitive Python continuation, versus 42.33 without drafting. The first unseen LRU cache request reached 44.78 versus 44.52 tokens/s, with no accepted drafts. Later repeats can reuse text across requests. Some generated output hashes differed. The repetitive result is not representative of general coding speed.

To reproduce from the project root after setup, run `python3 benchmarks/speed.py initial`. Run `benchmarks/speed-build.sh` to build a NEON/I8MM/BF16 variant without SVE, then `benchmarks/speed-quant.sh` and `python3 benchmarks/speed.py compare`. The quantization script downloads the original weights again if needed. Budget about 210 GiB free for the complete workflow. Raw output stays under results/speed.

## Quantization and follow-up tests

The initial sweeps and both conversions are complete. The Q4_0 test file is 16.74 GiB. The mixed candidate is 17.60 GiB with 46 Q4_0 expert tensors, 118 Q8_0 tensors and 237 F32 tensors. Both originate from the pinned BF16 conversion.

The [application checks](RESULTS.md#coding-checks) include ten Python questions with thinking on and off. The [additional experiments](RESULTS.md#additional-experiments) cover draft decoding, prefix reuse, the isolated Q5 kernel, and failed accelerator placement and handoff attempts.

Run `python3 benchmarks/speed.py unique` and `python3 benchmarks/speed-quality.py base q40 mixed` after conversion for the additional coding tests. The optional custom placement experiment requires the A16-specific local handoff build and firmware. It is separate from stock llama.cpp.

## GGUF validation and current results

- [x] Match all 401 tensor names and shapes against BF16. Check alignment, non-overlap, bounds and the end of the file.
- [x] Match 43 architecture and tokenizer fields, including vocabulary and chat template.
- [x] Run short chat, Python generation and mock tool checks on all three files with both CPU builds. All six configurations passed.
- [x] Compare six different Python continuations. Median generation was 43.07 tokens/s without drafting and 43.46, 43.36 and 43.81 at caps of 4, 8 and 16. Only 6–7 draft tokens were accepted across each six-request set.
- [x] Repeat the ten Python output questions with both thinking settings on all models.
- [x] Measure repeated prompt savings, custom kernel throughput and selective accelerator placement.
- [x] Scan tensor values with llama.cpp, compare code perplexity and measure prediction divergence against the BF16 reference.
- [x] Verify local and hosted SHA-256 hashes, public range requests and the original download. Retain the original model.

### CPU build comparison

Generation tokens/s, median of three 128-token requests for each prompt. All runs used 12 threads on CPUs 6–17. These short synthetic timings ran alongside background file transfers. Differences of a few percent warrant repeat testing.

| Model | Native repeated code | Native LRU prompt | Alternate repeated code | Alternate LRU prompt |
|---|---:|---:|---:|---:|
| Q4_K_M | 41.88 | 42.26 | 40.61 | 43.48 |
| Q4_0 | 37.82 | 40.44 | 45.23 | 49.25 |
| Q4_0 experts with Q8_0 | 38.32 | 39.25 | 39.60 | 39.61 |

### Validation commands

Run before deleting temporary BF16 weights. The distribution pilot uses a fixed source file from commit `ad9d987` and requires that commit in your clone. Use BF16 reference logits for all three candidates. Keep BF16 until the results have been verified.

```bash
PYTHONPATH=llama.cpp/gguf-py .venv/bin/python benchmarks/validate.py
benchmarks/distribution.sh
python3 benchmarks/prefix.py
```

The custom Q5_0 trial is restricted to the pinned little-endian ARM64 build and the tested tensor shapes. It is experimental and isolated from the standard launcher. The alternate placement tests also require the prior local A16 accelerator builds described above.

```bash
mkdir -p results/speed
cc -O3 -fPIC -shared -march=armv8.6-a+dotprod kernels/q5.c -o results/speed/q5.so
python3 kernels/check.py
python3 benchmarks/custom.py
```


## Quality and repeat checks

Follow [PLAN.md](PLAN.md) for the current run order and cleanup conditions. The three-chunk distribution.sh run is a pilot only. Use `python3 benchmarks/kld.py` before cleanup. Require both corpora and all six comparisons. If the reference is later removed, saved logits can be reused with the same configuration. Do not use a stale completion marker.

Run `python3 benchmarks/repeat.py --require-idle` for shuffled CPU trials and add `--configs benchmarks/repeat-accel.example.json` for local accelerator controls. Rebuild a report with `--analyze results/repeat/<timestamp>/runs.jsonl`. Both scripts take the same inference lock. Keep older standalone commands separate.

All six [BF16 comparisons](QUALITY.md) completed on the two evaluation corpora.
