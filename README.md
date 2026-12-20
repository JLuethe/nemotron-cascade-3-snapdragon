# Nemotron Cascade 3 on Snapdragon X2 Elite

[V2b experiments](research/v2/README.md) compare a same-size IQ4_NL build against the V1 Q4_0 control on Snapdragon. The downloads below are V1 and the original baseline.

We wanted to run [NVIDIA Nemotron Labs Cascade 3 30B A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) on an ASUS Zenbook A16 with 48 GB of shared memory and ARM64 Linux. Our first 4-bit preset produced a larger file than we expected. Looking at the tensor shapes led us to try different formats for routed experts and shared weights.

[Illustrated walkthrough](docs/notes/README.md) · [Why the first file was larger](#why-the-first-gguf-was-larger-than-expected) · [BF16 comparisons](QUALITY.md) · [Laptop results](RESULTS.md) · [Reproduction checklist](PLAN.md)

[![Cascade 3 on Snapdragon. Six of 128 experts per layer, a 256-weight block mismatch and a mixed GGUF averaging 4.79 bits per weight.](docs/notes/01-overview.png)](docs/notes/README.md)

## Download the GGUFs

| Community conversion | File size | Direct download |
|---|---:|---|
| Mixed precision (experimental) | 17.60 GiB | [cascade-3-Q4_0-experts-Q8_0.gguf](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/main/cascade-3-Q4_0-experts-Q8_0.gguf?download=true) |
| Q4_K_M (original baseline) | 22.83 GiB | [cascade-3-Q4_K_M.gguf](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/main/cascade-3-Q4_K_M.gguf?download=true) |

[Model card](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) · [SHA-256 checksums](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/main/SHA256SUMS) · [Model license](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/main/LICENSE) · [Notices](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/main/NOTICE)

## Quick start

These commands target the A16's CPU IDs 6–17. Use Git, Bash, Python 3, uv, CMake, Make, a C++ compiler, curl, util-linux and the Hugging Face CLI (`hf`). For a different CPU, adjust the affinity in [the launcher](scripts/serve.sh) and benchmark scripts.

```bash
git clone https://github.com/JLuethe/nemotron-cascade-3-snapdragon.git
cd nemotron-cascade-3-snapdragon
scripts/setup.sh
```

Choose one file. For the baseline set `file=cascade-3-Q4_K_M.gguf` instead. The following commands download only the selected GGUF and its supporting files.

```bash
file=cascade-3-Q4_0-experts-Q8_0.gguf
hf download Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF "$file" SHA256SUMS LICENSE NOTICE --local-dir models &&
(cd models && awk -v f="$file" '$2 == f' SHA256SUMS | sha256sum -c -) &&
export MODEL="models/$file" &&
scripts/serve.sh
```

Open http://127.0.0.1:8093 in a browser. The [server](#run) uses an 8K context by default. The native mixed model reached 34.76 GiB peak resident memory in a short 8K check. Leave thinking enabled for automatic tool selection. See [tool checks](RESULTS.md#tool-calling) and [memory settings](#lower-memory-use).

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

[See the block diagram and actual fallback examples](docs/notes/README.md#3-reading-the-conversion-log).

The mixed file is 5.23 GiB smaller than Q4_K_M. It also matched BF16's most likely next token more often on our Python and WikiText-2 samples. Those checks measure agreement with BF16. Coding ability needs separate tests.

[Quality measurements](QUALITY.md) · [Mixed conversion script](benchmarks/speed-quant.sh) · [llama.cpp fallback logic](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/src/llama-quant.cpp#L470-L510)

To inspect either file after setup, run this from the project root. Replace the path with the selected GGUF. It reads tensor metadata and calculates the average from the full file size.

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

Skip this section if you downloaded a GGUF. To convert from NVIDIA weights, run the clone and setup steps above. The setup script pins llama.cpp at `59b7165`. Both routes start from BF16. Neither uses an importance matrix or retraining.

| Goal | Command after setup | Local output in `models/` |
|---|---|---|
| Mixed only | `benchmarks/speed-quant.sh mixed` | `speed-mixed.gguf` |
| Original baseline | `scripts/convert.sh` | `cascade-3-Q4_K_M.gguf` |
| Mixed and plain Q4_0 | `benchmarks/speed-quant.sh` | `speed-mixed.gguf` and `speed-q40.gguf` |

For a fresh run of all three formats, budget about 210 GiB of free space including room for validation. Run `scripts/convert.sh` **first**, then `benchmarks/speed-quant.sh`. The second script hard-links the existing BF16 file as `models/speed-bf16.gguf` so the two names share storage. If all requested outputs already exist, the script checks them and skips reference preparation. Keep the BF16 reference for the [validation steps](PLAN.md).

The downloader checks the pinned NVIDIA shards. Conversions use temporary files and write SHA-256 sidecars. Local builds use different filenames from the mixed download. To run your own mixed conversion, use

```bash
export MODEL=models/speed-mixed.gguf
scripts/serve.sh
```

## Run

```bash
scripts/serve.sh
```

The OpenAI-compatible endpoint listens on http://127.0.0.1:8093/v1 with one slot and an 8192-token context. Override `PORT` or `CONTEXT` in the environment. Both the launcher and smoke tests read `MODEL`. If it is unset they use `models/cascade-3-Q4_K_M.gguf`.

## Test

For an offline check of file selection, reference reuse and checksum handling, run `tests/workflow.sh`. It uses stand-in tools in a temporary directory. For actual inference tests, use the command below.

Stop the interactive server and run this in the same shell to keep the selected model.

```bash
benchmarks/run.sh
```

This starts a temporary server at 8K and then 32K context capacity, checks short replies, Python syntax against an expected syntax tree and a mock tool call, then measures prompt processing and generation. The checks use short prompts and do not measure long-context accuracy. Inspect results/ for response JSON, server logs and llama-bench timings. No generated code is executed.

See the [reproduction checklist](PLAN.md) for comparison steps. Review [NVIDIA's license](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#license) before redistributing model files.

## Extended experiments

After conversion and smoke tests, run `python3 benchmarks/extended.py` from the project root. It uses the local Qwen4 model and accelerator packages when available. Set QWEN_MODEL and ACCEL_ROOT to override the sibling project paths. Results go to results/summary.md. The benchmark does not change the default inference service.

See the [CPU optimization plan and measurements](SPEED.md) for draft decoding, scheduling and quantization experiments.

## Lower memory use

Run `LOW_MEMORY=1 scripts/serve.sh` to disable weight repacking. Across [five native Q4_K_M rounds](CPU.md), median peak RSS fell from 30.53 to 23.30 GiB. Generation went from 44.83 to 44.60 tokens/s and prompt processing from 106.02 to 97.08 tokens/s. Savings may differ for the mixed file.

## Replication and licensing

Run `python3 benchmarks/repeat.py --require-idle` for five shuffled rounds of Q4_K_M CPU settings. Logs and summaries are under `results/repeat/`. No other llama-server should be running. See [validation and experiment details](SPEED.md).

The prebuilt Vulkan, Hexagon and split execution experiments are **local-only**. They depend on external llama-b12973 binaries, ASUS firmware, a custom FastRPC build and, for split execution, a separate patched server under the sibling qwen4-cpu/accel-research directory. They are not bundled. To test the stock pinned Vulkan path with Vulkan headers, loader and glslc installed, run `benchmarks/vulkan-build.sh` then `python3 benchmarks/paired.py pinned`.

Original repository scripts and code use the [MIT license](LICENSE). NVIDIA model materials remain under OpenMDW-1.1. Third-party dependencies retain their own licenses.
