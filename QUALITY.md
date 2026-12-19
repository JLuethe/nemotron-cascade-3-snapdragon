# Quantization quality against BF16

40 chunks × 255 scored tokens per corpus. The code sample uses llama.cpp Python files. Prose uses WikiText-2 test. Lower mean KL and a perplexity ratio near one indicate closer predictions.

| Model | Corpus | PPL ratio | Mean KL | 99th percentile | Maximum | Same top token | RMS Δp |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | code | 1.01981 | 0.08451 | 0.95573 | 18.8635 | 91.60% | 9.24% |
| Q4_K_M | wiki | 1.02269 | 0.16383 | 1.29337 | 5.9116 | 83.06% | 10.53% |
| Q4_0 (local test) | code | 1.13560 | 0.19737 | 2.34221 | 16.2969 | 86.72% | 15.22% |
| Q4_0 (local test) | wiki | 1.19574 | 0.32291 | 2.28157 | 13.1486 | 75.52% | 15.10% |
| Mixed Q4_0 experts + Q8_0 | code | 1.00512 | 0.03010 | 0.33249 | 7.7842 | 94.98% | 5.53% |
| Mixed Q4_0 experts + Q8_0 | wiki | 1.00763 | 0.08920 | 0.85866 | 6.3843 | 87.60% | 7.83% |

All three models used the same saved BF16 log probabilities. The mixed candidate most closely tracked this reference by mean KL and top-token agreement on both samples. This does not establish coding accuracy, agent reliability or faster inference. No importance matrix was used. The plain Q4_0 is a local comparison only.

Reproduce with [kld.py](https://github.com/JLuethe/nemotron-cascade-3-snapdragon/blob/main/benchmarks/kld.py) at llama.cpp revision 59b7165. Each corpus covers 10,200 scored positions. The BF16 GGUF SHA-256 is `b7cb9bedbbb8cd809f2371948371f67568b07ea9b112c761bb2860b5502c130f`.
