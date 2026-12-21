# Cascade 3 expert format decision

Keep V1 as the general CPU default. V2b is a same-size alternative worth evaluating on prose. The improvement in how closely it tracks BF16 on WikiText-2 does not extend to the Python corpus. V2b also had slightly higher perplexity on both corpora.

| Candidate | Evidence | Decision |
|---|---|---|
| V1, Q4_0 | Complete control in both corpora | Retain for general use |
| V2b, IQ4_NL | Full paired KL, eight short documents and four-core timings | Keep as an opt-in research candidate |
| V2a, calibrated IQ4_NL | [Built and tested on Python and partial WikiText](CALIBRATED.md) | Retain as a Python research candidate |
| V2c, IQ4_NL up and Q5_0 down | Slice errors only, no complete model | Revisit when at least 40 GiB is free for a separate build |

## Matched BF16 comparisons

Each model used the same 40 chunks per corpus, 512 tokens per chunk, scoring the last 255 next-token predictions for **10,200 predictions per corpus per model**. The CPU-only candidates used cores 0–3 with four threads, batch and microbatch 512, no repacking. Both referenced the original immutable BF16 log probabilities. These saved files were computed with 12 threads at batch 2048. Checks covered the reference and corpus hashes, binary identity, model checksum, dimensions and completed record count. The long run order was V1 code, V2b code, V2b prose, V1 prose. The thermal guard peaked at 56.0°C over the four runs.

| Corpus | Model | Mean KL ↓ | 99th pct KL | Maximum KL | Same winner | Perplexity | BF16 perplexity |
|---|---|---:|---:|---:|---:|---:|---:|
| Python | [V1](evidence/v1-code-40.json) | 0.030095 | 0.332492 | 7.784205 | 94.980% | 3.06945 | 3.05382 |
| Python | [V2b](evidence/v2b-code-40.json) | 0.030337 | 0.329937 | 18.229321 | 95.147% | 3.06953 | 3.05382 |
| WikiText-2 | [V1](evidence/v1-wiki-40.json) | 0.089199 | 0.858659 | 6.384330 | 87.598% | 8.84308 | 8.77613 |
| WikiText-2 | [V2b](evidence/v2b-wiki-40.json) | 0.057879 | 0.530326 | 2.295681 | 89.804% | 8.92029 | 8.77613 |

The prose mean KL decreased 35.1% and winner agreement rose 2.206 percentage points. On code, the first 255 positions favored V2b substantially, but the complete comparison yielded a 0.8% higher mean KL and a larger maximum divergence. The [short paired loss interval](README.md#matched-short-evaluation) includes zero. None of these tests measure task accuracy on independent completions.

To reproduce, use the pinned checkout and run paired_kld.py separately under the lab guard with taskset -c 0-3. Arguments are the read-only V1 reference directory, V1 GGUF, model name (v1 or v2b), corpus (code or wiki) and --chunks 40. The default is a one-chunk smoke check. Use a fresh results directory containing the verified build receipts. Logs are retained locally. Never use a candidate as its own reference.

## Replaying code outliers

The [estimated chunk means](evidence/segments.csv) come from differencing cumulative means printed to five decimals, weighted by chunk count. Chunk 20 had the largest estimated mean KL for both candidates. Chunk 3 had the largest estimated increase with V2b.

The independent CPU probe replayed these two chunks from saved token IDs using the pinned tool's BOS, output position and reference cutoffs. All four replay means agreed with the logged means within rounding error. At chunk 20, zero-based logit position 410, BF16 assigned 0.71991 probability to its preferred token. [V1](evidence/v1-code-tail.csv) assigned that token 0.000114 and [V2b](evidence/v2b-code-tail.csv) assigned 4.93 × 10⁻⁹. The corresponding KL values were 7.78421 and 18.22932, matching both full-run maxima. The observed next token had lower loss than BF16 in both cases. Disagreement with the reference distribution and prediction of the observed token measure different things.

Build tail.cpp against the pinned CPU libraries with C++17. Under the same guard and four-core affinity, pass the candidate GGUF, base-code.kld and chunk numbers 3 and 20. Save the CSV as v1-code-tail.csv or v2b-code-tail.csv alongside the 40-chunk logs. Run segments.py on that directory to check reproduction. No prompt text or token IDs appear in the exported tables.

## Longer CPU timing control

[The 512 prompt and 128 generation samples](evidence/pp512.csv) followed the same four-core protocol and launch order as the short benchmark. Each synthetic benchmark starts at depth zero. Peak temperature was 54.0°C. Mean prompt speed was 27.315 tokens/s for V1 and 27.166 for V2b (−0.55%). Generation was 17.671 and 17.644 respectively (−0.15%). These two process launches per model do not establish a repeatable speed difference. Compare within this limited-core pair only.

## Calibration follow-up

[All 128 synthetic records](ROUTING.md) still left 140 V1 and 141 V2b layer–expert pairs unobserved. Use a broader corpus for a future calibrated model. Keep V1 as the general default.
