# Quantizing Cascade 3 on a Snapdragon laptop

These four slides follow the conversion from the first Q4_K_M run to the experimental mixed GGUF. Select an image for the full-size version. The [project README](../../README.md) includes the commands and an accessible text explanation of the tensor choices.

## 1. The first file

![The original preset averaged 6.21 bits per weight. Choosing formats by tensor role brought the file average to 4.79.](01-overview.png)

## 2. Predicting a token

![The model interleaves 23 Mamba, 23 mixture-of-experts and six attention layers. Each MoE layer combines six routed experts with one shared expert.](02-token.png)

The colored strip follows the actual layer order. The six highlighted experts illustrate one possible selection. After the last layer, the output projection scores possible next tokens and the sampler chooses one.

## 3. Reading the conversion log

![A row with 1,856 weights has room for seven blocks of 256 with 64 weights left over. It divides evenly into 58 blocks of 32.](03-blocks.png)

The log examples show individual tensors. The requested format can vary across layers, even for rows of the same width.

## 4. Choosing formats

![Conversion from 58.82 GiB of NVIDIA weights through BF16 GGUF to a 17.60 GiB file containing Q4_0 routed expert projections, Q8_0 shared projections and FP32 small tensors.](04-formats.png)

[Compare predictions with BF16](../../QUALITY.md) · [Review the laptop tests](../../RESULTS.md)
