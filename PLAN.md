# Cascade 3 on Snapdragon X2 Elite

## December 19 revision · release criteria

This section supersedes the original schedule and cleanup rules below. The Q4_K_M release is unchanged. Mixed publication is paused. Keep BF16 until the quality comparisons have finished and been reviewed.

1. Save BF16 reference logits on the pinned Python sample with llama-perplexity. Compare all three GGUFs using the same tokens, KL divergence, perplexity and top-token agreement. Use a clearly labeled Q8_0 fallback only if BF16 proves infeasible. Run full numerical tensor checks. Publish the mixed variant only as experimental after these results are available.
2. Fix download recovery, server lifecycle, port selection, thinking and truncation scoring, tool matrix and draft token comparison. Include llama-perplexity in setup.
3. Check Qwen service state, log CPU frequencies and thermal zones and run at least five interleaved observations per setting with ranges. Treat identical repeats as noise controls. Recheck 256 versus 512 microbatches.
4. Compare each prebuilt accelerator against its own CPU control and isolate operation offload. Build Vulkan at the pinned commit and try CPU-resident experts. Record device placement. Local accelerator dependencies are optional.
5. Run custom kernel, prompt reuse and selective placement experiments separately. Keep exploratory findings distinct from replicated measurements.
6. Document limitations, low-memory operation and code licensing. Publish results and verify any new download before cleanup.

## Original schedule and completed work

## Overnight target · December 18–19, 2026 · Pacific time

Complete phases 1, 2 and 3A before morning. Start the accelerator experiments in order once the CPU work has finished. The times below are estimates of effort, not fixed waits. Run one model at a time and leave the existing Qwen4 service configuration alone.

| Order | Work | Estimated time | Deliverable |
|---|---|---|---|
| 1 | Convert and validate Cascade 3 | 45–90 min including transfer | Checked Q4_K_M GGUF, SHA-256 and chat checks |
| 2 | Compare with Qwen4 and document | 15–30 min | Matched CPU measurements, storage cleanup when safe |
| 3A | Tune Oryon CPU | 1–3 h | Repeated measurements and a recommended configuration |
| 3B | Experiment with Adreno GPU | 3–8 h research budget | Vulkan partial offload measurements or a specific blocker |
| 3C | Experiment with Hexagon NPU | 1–3 days research budget | HTP feasibility, supported offload measurements or a specific blocker |

## 1. Conversion and validation

Reserve 155 GiB for the [NVIDIA checkpoint](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B), BF16 intermediate, final Q4_K_M and tools. Use the pinned revisions in scripts/setup.sh and scripts/download.py. Resume partial transfers and verify all 13 shard hashes. Check the GGUF metadata, file boundaries, vocabulary, template and quantization. Save a checksum and run an isolated loopback server. Test chat, a Python lambda and a mock tool at 8K and 32K context capacity. These short prompts do not test long-context accuracy.

## 2. Comparison and cleanup

Run Cascade 3 Q4_K_M and Qwen4 35B A3B UD-Q4_K_XL with the same CPU binary, 12 threads on cores 6–17, 8K context and identical synthetic prompts. Compare prompt and generation rates, first-token latency and peak resident memory. This compares local quantizations, not model quality or a speculative decoding setup. Keep Qwen4 as the default.

After both smoke tests pass, verify the final checksum again following a fresh server load. Only then remove the 13 source shards and BF16 intermediate created by this run. Retain the GGUF, checksum, source metadata and logs. Preserve intermediates if validation fails.

## 3A. Oryon CPU

Sweep 6, 8, 10, 12 and 18 threads with explicit core affinity. Compare microbatch sizes and weight repacking. Repeat promising candidates against the baseline. Rank by estimated time for 512 prompt tokens and 128 generated tokens. Keep a local recommendation and publish aggregate measurements. Do not change the system-wide CPU governor or Qwen4 settings.

## 3B. Adreno GPU

After CPU tuning, probe Vulkan and verify device identity. Try partial layer offload in increasing steps. Check actual layer placement, arithmetic and performance against CPU. Stop increasing offload on errors. Keep the CPU path available. Explore larger splits only if results justify them.

## 3C. Hexagon NPU

After Adreno, check FastRPC access, DMA heap access and HTP backend discovery. Try a small offload first and verify placement and output before increasing it. Record unsupported operations or access failures. Do not change device permissions or run inference as root.

## Unattended operation

Run with standard input closed, bounded attempts and local logs. Continue independent comparisons after individual failures. Skip dependent work when model validation or device discovery fails. Publish only generated aggregate tables to RESULTS.md. Keep raw responses, local paths, models and logs out of Git. If publishing fails, keep the report locally. The automated accelerator sweeps are initial experiments. Further driver or kernel work depends on those results.
