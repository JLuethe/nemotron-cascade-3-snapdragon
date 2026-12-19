# Nemotron Cascade 3 on Snapdragon X2 Elite

Run [NVIDIA Nemotron Labs Cascade 3 30B A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) locally on an ASUS Zenbook A16 with 48 GB of shared memory and ARM64 Linux.

The model activates about 3 billion parameters per token, but the full checkpoint still occupies 63.16 GB. Q4_K_M reduces the memory needed to keep the experts available during inference. This project targets the Oryon CPU using llama.cpp. The [experiment plan](PLAN.md) covers CPU tuning followed by Adreno Vulkan and Hexagon HTP trials.

See [the December 19 results](RESULTS.md) for the shuffled trials, tool-call limitations and CPU-only Snapdragon release comparison.

## Download the GGUFs

[Experimental mixed GGUF · 17.60 GiB](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/main/cascade-3-Q4_0-experts-Q8_0.gguf?download=true) · [BF16 quality comparisons](QUALITY.md)

The mixed file keeps routed experts at Q4_0 and other quantized weights at Q8_0. It tracked BF16 more closely on both samples. Use `cascade-3-Q4_0-experts-Q8_0.gguf` in the download command below and run `MODEL=models/cascade-3-Q4_0-experts-Q8_0.gguf scripts/serve.sh` to try it.

### Original Q4_K_M

[![Download Q4_K_M GGUF](https://img.shields.io/badge/Download_Q4__K__M_GGUF-22.83_GiB-176b49)](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/main/cascade-3-Q4_K_M.gguf?download=true) · [Hugging Face model card](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · [SHA-256](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/main/SHA256SUMS) · [License](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/main/LICENSE) · [Origin notices](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/main/NOTICE)

This community quantization is ready to use with a compatible llama.cpp build. To download the model and its accompanying files from the project root with the Hugging Face CLI, run

```bash
hf download Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF cascade-3-Q4_K_M.gguf SHA256SUMS LICENSE NOTICE --local-dir models
(cd models && sha256sum --ignore-missing -c SHA256SUMS)
```

Run `scripts/setup.sh` if you need the local CPU build. With the prebuilt GGUF you can skip conversion and go straight to [Run](#run).

The [CPU benchmarks](RESULTS.md) cover prompt processing and generation on the Zenbook A16. Chat and a basic Python generation check passed. Short mock tool tests passed at 8K and 32K context capacity with thinking enabled. With thinking disabled, automatic tool selection returned prose. See [the settings matrix](RESULTS.md#tool-calling).

## Why the first GGUF was larger than expected

We tried Q4_K_M on a Snapdragon laptop and got a 22.83 GiB file. That works out to **6.21 bits per weight**. Q4_K_M already mixes formats, but the conversion log showed something else going on in the largest tensors.

Q4_K and Q6_K need rows that divide evenly into blocks of 256 weights. One expert matrix has 1,856 weights per row. Seven blocks fit, with 64 weights left over. llama.cpp switched the **whole tensor** to a compatible format. The other routed expert row width, 2,688, also failed that check.

We checked all 46 routed expert tensors in the GGUF against the log. **35 ended up in Q5_0 and 11 in Q8_0.** Together those tensors hold about 93% of the model's weights. Each mixture-of-experts layer selects six of 128 routed experts per token, but the file stores them all.

| GGUF | Routed expert matrices | File size | Bits per weight |
|---|---|---:|---:|
| Q4_K_M | 35 Q5_0 and 11 Q8_0 | 22.83 GiB | 6.21 |
| Experimental mixed | 46 Q4_0 | 17.60 GiB | 4.79 |

We calculated each average as the file size in bytes times eight divided by the parameter count. That includes scales and GGUF metadata. Runtime memory also depends on repacking, context and buffers.

### How we chose the formats

We started again from the BF16 GGUF. Q4_0 and Q8_0 use 32-weight blocks, so both expert row widths fit evenly. We chose to spend fewer bits on the large pool of routed experts and more on paths shared across tokens.

| Format | Tensors | What we stored |
|---|---:|---|
| Q4_0 | 46 | Routed expert up and down projections |
| Q8_0 | 118 | Attention and Mamba projections, shared expert projections, token embeddings and output weights |
| FP32 | 237 | Router weights, normalization weights, biases and other small tensors |

The mixed file is 5.23 GiB smaller than Q4_K_M. It also matched BF16's most likely next token more often on our Python and WikiText-2 samples. Those checks measure agreement with BF16. Coding ability needs separate tests.

[Quality measurements](QUALITY.md) · [Mixed conversion script](benchmarks/speed-quant.sh) · [llama.cpp fallback logic](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/src/llama-quant.cpp#L470-L510)

To inspect either file after setup, run this from the project root. It reads tensor metadata and calculates the average from the full file size.

```bash
PYTHONPATH=llama.cpp/gguf-py .venv/bin/python - models/cascade-3-Q4_K_M.gguf <<'PYTHON'
from collections import Counter
from pathlib import Path
import sys
from gguf import GGUFReader

path = Path(sys.argv[1])
tensors = GGUFReader(path).tensors
count = sum(int(t.n_elements) for t in tensors)
print(f"{path.stat().st_size * 8 / count:.2f} bits per weight")
print(Counter(t.tensor_type.name for t in tensors if "_exps." in t.name))
PYTHON
```

## Build and convert

Use a 64-bit Linux machine with Git, Bash, Python 3, uv, CMake, Make, a C++ compiler, curl and util-linux. Allow 155 GiB for this workflow plus free space for normal system use. The scripts target CPU IDs 6–17 on the A16. Adjust the affinity for other hardware.

```bash
git clone https://github.com/JLuethe/nemotron-cascade-3-snapdragon.git
cd nemotron-cascade-3-snapdragon
scripts/setup.sh
scripts/convert.sh
```

The download script checks each shard against NVIDIA's pinned metadata. Interrupted transfers can resume by rerunning the conversion command. The converter writes a BF16 intermediate before producing a Q4_K_M GGUF and SHA-256 checksum under models/. The original shards and intermediate remain on disk for recovery until you remove them after testing.

## Run

```bash
scripts/serve.sh
```

The OpenAI-compatible endpoint listens on http://127.0.0.1:8093/v1 with one slot and an 8192-token context. Override PORT or CONTEXT in the environment.

## Test

Stop the interactive server before running the following command.

```bash
benchmarks/run.sh
```

This starts a temporary server at 8K and then 32K context capacity, checks short replies, Python syntax against an expected syntax tree and a mock tool call, then measures prompt processing and generation. The checks use short prompts and do not measure long-context accuracy. Inspect results/ for response JSON, server logs and llama-bench timings. No generated code is executed.

See [the plan](PLAN.md) for storage estimates and comparison steps. Review [NVIDIA's license](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#license) before redistributing model files.

## Extended experiments

After conversion and smoke tests, run `python3 benchmarks/extended.py` from the project root. It uses the local Qwen4 model and accelerator packages when available. Set QWEN_MODEL and ACCEL_ROOT to override the sibling project paths. Results go to results/summary.md. The benchmark does not change the default inference service. The local overnight scheduler handles cleanup and publication separately.

See the [CPU optimization plan and measurements](SPEED.md) for draft decoding, scheduling and quantization experiments.

## Lower memory use

Run `LOW_MEMORY=1 scripts/serve.sh` to disable weight repacking. In the initial A16 screen peak RSS fell from 30.52 to 23.30 GiB. Decode measured 43.38 versus 43.13 tokens/s. Prompt processing fell from 115.89 to 97.60 tokens/s. These are individual screening medians, not guaranteed savings.

## Replication and licensing

Run `python3 benchmarks/paired.py cpu` for five interleaved rounds. Each trial logs frequencies and thermal sensors before and after the timed session in results/paired-*/records.jsonl. No other llama-server should be running. See [validation and experiment details](SPEED.md).

The prebuilt Vulkan, Hexagon and split execution experiments are **local-only**. They depend on external llama-b12973 binaries, ASUS firmware, a custom FastRPC build and, for split execution, a separate patched server under the sibling qwen4-cpu/accel-research directory. They are not bundled. To test the stock pinned Vulkan path with Vulkan headers, loader and glslc installed, run `benchmarks/vulkan-build.sh` then `python3 benchmarks/paired.py pinned`.

Original repository scripts and code use the [MIT license](LICENSE). NVIDIA model materials remain under OpenMDW-1.1. Third-party dependencies retain their own licenses.
