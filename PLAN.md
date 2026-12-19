# Nemotron Cascade 3 Q4_K_M on the Zenbook A16

Prepare one local CPU model for coding. Keep the existing Qwen4 service, models, and tuned build unchanged.

## Budget

- Reserve 155 GiB of free space for the local conversion. The [NVIDIA checkpoint](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/main) is 58.82 GiB across 13 shards. Allow about 59 GiB for the BF16 GGUF, 23–25 GiB for Q4_K_M, and the rest for tools and overhead. Use a single download directory and avoid a separate temporary GGUF copy.
- Plan on 45–90 minutes at 500 Mbps sustained, including setup and a short test. At 100 Mbps the download alone takes at least 84 minutes. These are estimates. Slow storage, dependency issues, or memory pressure could extend the run.
- Keep the laptop plugged in. Before each stage check disk and RAM availability. Pause if disk headroom drops below 20 GiB or sustained swapping starts.

## Execution order

1. Recheck Hugging Face for a trustworthy Q4_K_M GGUF derived from the exact [Cascade 3 checkpoint](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B). If one is available, verify provenance, file size and hash, then skip to testing. Otherwise use the following conversion steps.
2. Work in a new ~/local-ai/nemotron-cascade-3-snapdragon directory. Start with a clean copy of the local llama.cpp revision 59b7165. Build llama-quantize, llama-server and llama-bench in a separate CPU build. Install the checkout's conversion requirements in an isolated ARM64 Python environment. Verify imports, tool versions and NemotronHForCausalLM support before downloading weights.
3. Pin the NVIDIA repository revision. Download config, tokenizer, chat template, index and all 13 safetensors shards once into source/. Check shard sizes and SHA-256 hashes against the pinned repository metadata. Record the revision and hashes.
4. From the new directory, run the following with the virtual environment active. Use the converter's default lazy loading. Verify architecture, tensor count, 52 layers, 128 routed experts, tokenizer and chat template in the intermediate file before quantizing.

```bash
python llama.cpp/convert_hf_to_gguf.py models/source --outtype bf16 --outfile models/cascade-3-bf16.gguf
build/bin/llama-quantize models/cascade-3-bf16.gguf models/cascade-3-Q4_K_M.gguf Q4_K_M 12
```

5. Record the final hash and test locally. Check port availability first. Start with one slot and 8K context to match Qwen4. Use 12 threads on CPUs 6–17. Check the server log for the actual context allocation, tokenizer and template warnings.

```bash
sha256sum models/cascade-3-Q4_K_M.gguf > models/cascade-3-Q4_K_M.gguf.sha256
taskset -c 6-17 build/bin/llama-server -m models/cascade-3-Q4_K_M.gguf -ngl 0 -t 12 -tb 12 -c 8192 -np 1 --jinja --host 127.0.0.1 --port 8093
```

6. Verify a short answer, a coding task with a known unit test, and a harmless mock tool call with valid JSON arguments. Compare prompt processing, generation speed, time to first token and peak memory with Qwen4 under matching settings. Try 32K only after 8K works without sustained swap. Keep Qwen4 as the default.
7. Restart from the final GGUF alone and repeat the smoke test. After success remove only this run's downloaded weight shards and BF16 intermediate. Retain the Q4_K_M file, checksum, metadata, build details and benchmark logs. If a stage fails, preserve verified inputs for retry.
