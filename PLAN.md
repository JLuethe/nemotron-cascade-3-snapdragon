# Snapdragon Cascade 3 release checklist · December 19

## Next experiment

The [V2 research plan](research/v2/README.md) starts with uncalibrated IQ4_NL experts. Scripts and offline tests are prepared. Conversion and measurements are pending. The completed checklist below applies to V1.

## Release decisions

Completed December 19. Both [public model files](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/tree/main) passed size, checksum and anonymous range checks. The mixed file is experimental. [Quality](QUALITY.md) and [repeat results](RESULTS.md) document the tradeoffs and failed trials.

Both 40-chunk BF16 reference files, their hashes, metadata and the six comparison rows passed verification. The temporary BF16 conversion and source shards were then removed. The machine retains both reference logits, three local quantizations and raw telemetry. Future comparisons can reuse the verified logits with the original settings. The release checklist below records the run order.

## Reproducing the comparison

Start with the [build instructions](README.md#build-and-convert). On a fresh checkout run `scripts/convert.sh` followed by `benchmarks/speed-quant.sh` without arguments. The full validation suite needs the baseline, plain Q4_0, mixed and BF16 files under their local build names. Budget about 210 GiB free for the full workflow, including about 5 GiB for saved reference logits and headroom for temporary files. The published GGUF downloads alone are enough for inference.

The two BF16 paths can refer to the same inode. If reclaiming disk space after validation, check link counts with `ls -li models/*bf16.gguf`. Removing one hard link leaves the other in place.

## Execution order

1. **Validate the reference pipeline.** Finish the real three-chunk pilot with llama.cpp 59b7165. Verify 401 tensor shapes and 43 metadata fields, numerical validity, reference size and actual output statistics. A successful process exit alone is insufficient.
2. **Build the pinned Vulkan server.** Keep the stock CPU build and local b12973 accelerator packages for matched controls. The local packages and ASUS firmware are external dependencies.
3. **Measure fidelity before cleanup.** Run `python3 benchmarks/kld.py` on pinned llama.cpp Python code and WikiText-2 test, 40 chunks each, 512 tokens per chunk, 255 scored positions each. Attempt a batch of 2048 with four sequences. Fall back to 512 if necessary. Prefer BF16, not the original quantization, as the reference. A different reference requires an explicit label and a separate result set.
4. **Verify saved logits.** Require both corpora, expected header and exact size, a complete run and SHA-256 verification. Match the corpus, reference, runtime fingerprint, batch and chunk count on reuse. Only then write results/kld/base-complete.json. Compare all three GGUFs on both corpora. Require six valid rows, including PPL ratio, KL mean, 99th percentile, maximum, top-token agreement and RMS probability difference. Preserve raw results locally. If either corpus fails, retain BF16.
5. **Repeat CPU trials.** Run `python3 benchmarks/repeat.py --require-idle` for five seeded shuffled rounds of 512, 256 and no-repack. Restart the server, check arithmetic, discard one warm-up, and take the median of three measurements. Record power, other inference processes, pinned core frequencies and thermal zones. Compare matching rounds with 10,000 paired bootstrap resamples of the log time ratio. Require five pairs and a full 95% interval beyond ±3% before labeling an effect. Treat small samples as exploratory.
6. **Separate accelerator effects.** Run `python3 benchmarks/repeat.py --configs benchmarks/repeat-accel.example.json --require-idle`. Compare each binary against native CPU, then compare device-present zero layers against that binary's CPU result. Toggle operation offload at zero layers. Test all layers with routed experts on CPU. Do not infer actual device execution from discovery alone. Preserve placement logs.
7. **Finish application checks.** Compare first differing generated tokens for six Python prompts. Separate length limits and reasoning parser errors from wrong answers. Repeat all four tool settings at both context sizes. Check the experimental Q5 kernel, selective projections, CPU handoff and prefix reuse separately. Record failures alongside positive results.
8. **Publish and verify.** Update the model card and GitHub with aggregate results, reproducibility details and limitations. Verify public anonymous download, file size and hash for each published GGUF. Recheck the saved references and all six comparisons before deleting temporary source or BF16 files. No automatic cleanup from the pilot.

## Scheduling

The quality and repeat harnesses share results/inference.lock. Keep other workloads serialized as well. Do not overlap the older scripts or builds with timed inference. Missing data, an absent device, or rejected placement is an incomplete trial. Leave the existing Qwen installation unchanged. Report current service checks separately from historical evidence.
