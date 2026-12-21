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
