# Snapdragon X2 Elite measurements

## Model files

[Conversion notes](README.md#why-the-first-gguf-was-larger-than-expected) explain why the first preset averaged 6.21 bits per weight. The 17.60 GiB mixed file saved 5.23 GiB on disk compared with Q4_K_M. In the Snapdragon CPU build trials, median peak resident memory was **31.51 GiB for mixed and 30.49 GiB for Q4_K_M**. File size alone is a poor guide to memory use with repacking enabled.

## December 19 follow-up

**The experimental mixed model processed prompts fastest on the Snapdragon release binary running CPU-only.** In six paired rounds against Q4_K_M on that same binary, estimated time for 512 input and 128 output tokens fell by 36% (ratio 0.640, paired bootstrap interval 0.635–0.645). Prompt throughput increased from 126.80 to 340.83 tokens/s. Generation decreased from 46.49 to 44.72 tokens/s. These are synthetic, warmed-up measurements. They do not predict all coding workloads.

- [CPU settings](CPU.md) covers five rounds each. The 256 versus 512 microbatch effect was inside the 3% margin. Disabling repacking saved 7.23 GiB of peak RSS, with 6.1% higher estimated time.
- [CPU builds](BUILDS.md) compares native, pinned Vulkan, Vulkan release and Snapdragon release servers without accelerator offload. The label htp-cpu identifies the binary. No NPU layers were used. These tests require the external A16 packages. Run repeat.py with benchmarks/repeat-cpu-builds.json using five rounds with seed 19 and two supplemental rounds with seed 31.
- [Accelerator controls](ACCELERATORS.md) compare devices, operation offload and CPU-resident experts. Vulkan at zero layers with operation offload enabled sped up prompts and slowed generation relative to disabling it. The GPU split keeping experts on CPU cost more overall. The HTP split failed arithmetic five times. No accelerator path is recommended from these trials.
- [BF16 fidelity](QUALITY.md) covers 10,200 scored tokens per corpus. The mixed GGUF had the closest mean KL of these three candidates on both samples.

Across 115 shuffled starts the harness recorded USB power and no other detected llama-server, llama-perplexity or llama-bench process at each start. It recorded frequencies and thermal zones every half second. Three load timeouts and five arithmetic failures were excluded from timing. Bootstrap intervals are exploratory with these sample sizes.

### Coding checks

| Model | Thinking off, 32-token limit | Thinking on, 1024-token limit |
|---|---|---|
| Q4_K_M | 1 correct, 9 wrong | 9 correct, 1 truncated |
| Q4_0 | 2 correct, 8 wrong | 7 correct, 1 wrong, 2 truncated |
| Mixed | 2 correct, 8 wrong | 9 correct, 1 truncated |

These ten Python questions check exact output. Truncation is separate from a wrong answer. Every thinking-enabled response separated reasoning from content. Thinking and token budget changed together. The mixed model matched the tool matrix below on the native server, with peak process RSS of 34.76 GiB at 8K and 34.89 GiB at 32K during short requests. On the Snapdragon CPU-only binary both thinking-enabled calls passed, but both thinking-disabled calls failed, including required selection.

### Additional experiments

- All 18 drafted continuations matched the no-draft token sequence across six distinct prompts and three caps. Repetitive code benefited much more than first attempts. Different greedy outputs in earlier replay tests alone do not prove a decoding defect.
- The isolated Q5 kernel matched 896 dot products. Two exploratory LRU runs measured 49.05 tokens/s each against controls of 47.53 and 48.37. This is insufficient to change the default.
- Selective Adreno and Hexagon projection placement and the experimental HTP-to-CPU handoff all failed a chat smoke check. Exclude them from speed rankings.
- Reusing a 1,163-token Python prompt with only the ending changed reduced median second-request prompt evaluation from 11,797 ms to 60 ms across three pairs. The server evaluated four tokens on each cache hit. This is a best-case prefix test, not an end-to-end agent benchmark.

## Initial screen

8K context, one slot. Median of three timed requests after warm-up. Identical input text, 128 output tokens. First token includes localhost HTTP latency. Peak RSS includes file-backed pages. Accelerator trials use separate backend builds.

| Run | Threads | Microbatch | Repack | Prompt tok/s | Decode tok/s | First token ms | Peak GiB |
|---|---:|---:|---|---:|---:|---:|---:|
| Cascade Q4_K_M | 12 | 512 | True | 115.89 | 43.38 | 4359 | 30.52 |
| Qwen4 UD-Q4_K_XL | 12 | 512 | True | 123.55 | 26.08 | 4420 | 38.27 |
| CPU 6 | 6 | 512 | True | 60.02 | 29.22 | 8415 | 30.00 |
| CPU 8 | 8 | 512 | True | 77.10 | 35.19 | 6551 | 30.50 |
| CPU 10 | 10 | 512 | True | 92.37 | 39.81 | 5468 | 30.52 |
| CPU 18 | 18 | 512 | True | 114.01 | 12.14 | 4431 | 30.52 |
| CPU batch 128 | 12 | 128 | True | 99.48 | 34.50 | 5080 | 30.51 |
| CPU batch 256 | 12 | 256 | True | 104.60 | 43.22 | 4829 | 30.53 |
| CPU batch 512 | 12 | 512 | False | 97.60 | 43.13 | 5175 | 23.30 |
| Baseline repeat | 12 | 512 | True | 106.28 | 44.91 | 4753 | 30.50 |
| Baseline repeat 2 | 12 | 512 | True | 105.10 | 42.85 | 4806 | 30.52 |

The baseline won the initial screening score. Both repeats used that same configuration. Prompt medians ranged from 105.10 to 115.89 tokens/s and generation from 42.85 to 44.91. A 3% selection threshold was too narrow for that variability. This screen cannot distinguish microbatches 256 and 512. The Qwen service was inactive at follow-up. No journal entries established its state throughout the original run.

## Accelerator retries

The first Vulkan discovery command used a Qwen-specific launcher, and the initial HTP log lacked layer placement data. The retries used the native Vulkan executable and verbose placement logs. All eight configurations loaded the requested layer count and passed a short arithmetic check before timing.

| Backend | Offloaded layers | Prompt tok/s | Decode tok/s | First token ms |
|---|---:|---:|---:|---:|
| Adreno Vulkan | 1 | 122.98 | 22.31 | 4108 |
| Adreno Vulkan | 4 | 120.68 | 24.15 | 4186 |
| Adreno Vulkan | 8 | 127.62 | 19.58 | 3958 |
| Adreno Vulkan | 16 | 125.50 | 18.83 | 4025 |
| Adreno Vulkan | 24 | 131.49 | 16.60 | 3843 |
| Hexagon HTP | 1 | 128.66 | 20.43 | 3943 |
| Hexagon HTP | 2 | 131.16 | 19.79 | 3851 |
| Hexagon HTP | 4 | 136.00 | 20.73 | 3714 |

No accelerator configuration in this initial sweep beat the native CPU on decode. Prompt differences may reflect noise, compiler settings or operation placement. These runs cannot isolate an accelerator effect. The release binaries report the same source revision but have different build flags. Process RSS excludes some device allocations and is omitted for these trials.

## Tool calling

Short requests to the local llama.cpp chat endpoint with temperature 0, a mock lookup function and the prompt “Call lookup for Seattle.” A pass requires a structured lookup call with the city set to Seattle. No external function was executed.

| enable_thinking | tool_choice | 8K context | 32K context |
|---|---|---|---|
| false | auto | Prose only | Prose only |
| false | required | Pass | Pass |
| true | auto | Pass | Pass |
| true | required | Pass | Pass |

Use `chat_template_kwargs={"enable_thinking": true}` for automatic selection in this example. Both context allocations also passed the short chat and Python checks. This does not establish performance on long inputs or general tool reliability.
