# Snapdragon X2 Elite measurements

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
