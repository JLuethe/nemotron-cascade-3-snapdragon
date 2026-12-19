# Snapdragon CPU optimization plan

Use the published Q4_K_M as the control. Keep every candidate separate. Overlap the verified source download with CPU tests. Run inference trials serially on mains power.

1. Compare ordinary decoding with ngram-mod draft caps of 4, 8 and 16 on repeated Python and fresh generation. Record accepted drafts and check deterministic output.
2. Sweep strict CPU affinity, separate decode and prompt threads, and polling. Repeat a control to expose variance.
3. Restore the pinned NVIDIA shards, verify hashes and convert to BF16. Quantize Q4_0 directly from BF16.
4. Quantize routed experts to Q4_0 with higher precision elsewhere. Inspect actual storage, compare prompt and decode rates and check chat, code and structured tool calls.
5. Compare native ARM kernels against a separate optimized ARM build. Inspect kernel activity and retest the best settings against the control.

Record errors and continue independent trials. Rank only configurations that pass smoke checks. Retain raw measurements locally and report limitations. Do not replace the published model.

## Preliminary results

The first sweep reached 83.72 generated tokens/s with a draft cap of 16 on an intentionally repetitive Python continuation, versus 42.33 without drafting. The first unseen LRU cache request reached 44.78 versus 44.52 tokens/s, with no accepted drafts. Later repeats can reuse text across requests. Some generated output hashes differed. The repetitive result is not representative of general coding speed.

To reproduce from the project root after setup, run `python3 benchmarks/speed.py initial`. Run `benchmarks/speed-build.sh` to build a NEON/I8MM/BF16 variant without SVE, then `benchmarks/speed-quant.sh` and `python3 benchmarks/speed.py compare`. The quantization script downloads the original weights again if needed. Budget 180 GiB free. Raw output stays under results/speed.
