# Cascade V3 on Snapdragon

V3 keeps V2b except for blk.47.ffn_up_exps.weight. That tensor uses reference Q5_0 in place of IQ4_NL. This fits an extra 80 MiB and works in stock llama.cpp b12973. The file is 18,977,914,272 bytes (+0.42%). Btrfs reported 426.23 MiB exclusive after cloning unchanged extents. The internal model name is inherited. Use model.json to identify the changed tensor.

| CPU control | PPL ↓ | decode tok/s | peak RSS KiB |
|---|---:|---:|---:|
| V1 |18.889|9.89|18081588|
| V2a |18.827|9.83|18704508|
| V2b |19.276|9.72|17946012|
| V3 |19.227|9.75|18194372|
| V3 with resident copies |19.227|9.51|18361820|

Four held-out conversations, 383 predictions, plus four short first-line checks (all scored 4/4). Each process decoded 64 timed tokens across four prompts on cores 0–1 without repacking. See eval.json for faults, per-case losses and temperatures. These single runs include page-cache differences, particularly V2a on tmpfs. The small gain over V2b does not establish general superiority. Keep V2a as the accuracy control.

## Selection

Capture eight independent V2b histories. Rank on the first four and 16 interleaved rows per projection. Validate on the last four and 16 disjoint rows. The proxy weights squared BF16 reconstruction residuals by observed input energy. It ignores off-diagonal covariance. All 5,888 projections enter the ranking, including unobserved routes. At 80 MiB, individual upgrades save about 11% of held-out weighted error versus 5.7% for whole tensors. The held-out conversations also supply the perplexity check.

layout.py validates a split-bank index with original expert IDs and 32-byte alignment. It needs runtime routing to two tensors. Standard GGUF assigns one type per tensor, so only the whole-bank selection ships in this experiment. Q4_K and Q6_K estimates include zero padding to multiples of 256 and require a different runtime layout.

## Cache

Tune on four histories then cold-start on each validation history. With 368 total slots, LRU incurred 27,352 loads, decay 0.85 incurred 26,235, and fitted layer capacities incurred 26,225. Prefetch increased loads to 26,405. See cache.json for prediction horizons and Python bookkeeping costs.

The isolated single-context CPU module copies only layer 47 into 16 slots per projection. Both banks recorded 155 hits and 229 loads each (3,429,888 and 2,806,272 bytes per load). The CPU still reads every selected weight. Copies cost time and memory. No physical DRAM counter was available. The 10% traffic goal remains open.

## Reproduction

From the research checkout set H to the HexEngine lab and V1 to the original b12973 Cascade checkout with build/bin. Use the V2 inputs, NumPy, gguf-py and zstd. Create results/v3. Run capture.sh build 0 then capture.sh 1 through 7 with bash. Run traces.py, rank.py, cache.py, layout.py and build.py in this directory from the repository root under H/scripts/guard.py with external power and adequate disk headroom. Use bash research/v3/eval.sh build v3 v2b v1 v2a followed by bash research/v3/bank-test.sh and python3 research/v3/summary.py. Use a fresh output directory for new trials. Never replace an existing GGUF.

[Live mixed-precision dispatch and recovery check](MIXED.md)

## Exact answer regression checks

The earlier evaluator kept the first displayed line and token count. Both archived V2a runs produced the same four first lines and the same four reported NLL sums across 383 predictions. The 64 historical generated IDs cannot be inferred from those lines.

With a newly built evaluator set CASCADE_TOKEN_FILE to a fresh private path to save all eight input sequences and four generated sequences. Each generated record contains question index, emitted count, the early end token (−1 at the length limit) and emitted IDs. Writes occur outside the decode timer. A failed or interrupted capture must be discarded from comparisons. Do not publish these files because input tokens encode the source text.

The [CPU fixture](token-check.sh) creates an isolated executable and two independent cases with the same model and executable hashes, pinned b12973 tree, two workers on cores 0–1 and utilization cap 380. It requires the four local validation passages, H and V1 as above, M pointing to the retained small Llama control and a fresh private output directory. From the repository root run the following commands.

```bash
bash research/v3/token-check.sh "$D"
bash "$H/scripts/isolated-run.sh" "$D/negative" 2 1 30 taskset -c 0 uclampset -m 0 -M 380 \
  python3 research/v3/check-token-capture.py "$D"
```

On December 21 both control runs produced matching input IDs and 64/64 matching decisions. Peak 45.1°C. The two private captures had SHA-256 e54f6d5186de713e189d9cc50bcbe6ae8f51435a37fe53ce173fa58ed5a27e99. The checker rejected a truncated capture, unsuccessful exit, changed identity, altered prompt and a last-token change with unchanged displayed answer. These results validate the fixture only. A future Cascade comparison needs new full captures under the same build, linked libraries and CPU settings. No full Cascade model ran in this fixture.

### Pair identity and stopping decisions

The checker now reads the isolated runner's command record. It compares the CPU placement, utilization clamp, environment before the token-file argument and the evaluator wrapper. The private file destinations can differ. New runs hash the four local llama.cpp and GGML libraries alongside the executable and model. This fingerprints the files in LD_LIBRARY_PATH, without attesting to the loader's actual mappings. The original wrapper is accepted only against another original capture with two hashes.

The checker preserves the difference between an emitted ID and an early end decision with that same ID. Offline replay of the two existing small Llama controls retained 64/64 matching decisions. Nine malformed or incompatible pairs were rejected, including an altered clamp, a changed final emission into a stop, and missing or different library fingerprints. The six-hash cases used synthetic metadata. Peak 37.0°C. No new model run occurred and these controls cannot recover V2a's missing historical IDs.
