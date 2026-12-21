# Adaptive Cascade precision and route prediction

## Precision allocation

The [allocation](evidence/adaptive.json) covers all 5,888 up and down expert matrices across 23 routed layers. For each projection, quantize four BF16 rows to IQ4_NL and Q5_0 with ggml reference codecs. Rank by the squared error reduction weighted by the saved V2a input sum of squares. Evaluate on the next four rows. Each promotion costs 623,616 additional packed bytes for a full matrix. Unobserved experts receive zero score. The model did not run on the held-out weights.

| Allocation | Promoted matrices | Estimated extra MiB | Weighted error on held-out rows versus IQ4_NL |
|---|---:|---:|---:|
| IQ4_NL | 0 | 0 | 100% |
| Five whole tensors | 640 | 380.625 | 70.14% |
| Most frequently routed | 736 | 437.72 | 66.21% |
| Highest calibration benefit | 736 | 437.72 | 49.63% |
| All Q5_0 | 5,888 | 3,501.75 | 29.56% |

The adaptive allocation reduced this error estimate by 50.37% versus IQ4_NL. Both row splits reuse the same activation statistics. Adjacent rows are a small sample and this score ignores correlations. These ratios do not predict the change in model KL. Packed storage excludes metadata and alignment. A standard GGUF tensor has one type, so the per-expert map requires a split layout and compatible inference dispatch. Do not apply a per-expert override as a whole-tensor override.

## Prediction replay

[Trace measurements](evidence/predict.json) simulate per-layer caches on V1 and V2b. Learn transition counts and initial hot entries from the first four diverse windows. Evaluate the other four independently, excluding identical initial cache fills. LRU uses most-recent-first order within a token. The predictor fetches the single most likely successor when absent. The retention policy uses successor scores only to select among already loaded entries.

At 16 slots per layer, V2b LRU served 50.97% of requests with 33,427 loads. Speculative prediction served 51.11% but needed 35,365 loads. Predictive retention served 45.31% with 37,283 loads. Keep LRU as the control. These are logical expert loads, without hardware latency or page-cache modeling.

## Reproduction

Run under the lab guard from the V2 checkout. Use one BLAS thread and the pinned V1 Python environment. The first command requires the immutable BF16 model and V2a importance matrix. The second uses the saved paired diverse route traces.

```bash
"$V1/.venv/bin/python" research/v2/adaptive.py "$V1/build/bin/libggml-base.so"
python3 research/v2/predict.py
```

The [whole-tensor recipe](evidence/adaptive-plan.json) at 438 MiB selects the up projections in blocks 40, 43, 45, 47 and 49. Generate it with `python3 research/v2/adaptive_plan.py research/v2/evidence/adaptive.json 438`. It emits 46 exact override patterns. The extra 380.625 MiB is relative to a new model with IQ4_NL expert weights. A complete second GGUF would exceed the disk allowance. This recipe has no end-to-end inference results yet.

A subsequent policy discounts past counts by 0.8 per token and adds one per expert used. It selects from the current cache and the current token's experts after charging demand misses. It reduced loads at all six operating points with no prefetches.

| Slots per layer | V1 LRU | V1 discounted | V2b LRU | V2b discounted |
|---:|---:|---:|---:|---:|
| 8 | 42,305 | 41,788 | 42,302 | 41,787 |
| 16 | 33,468 | 32,660 | 33,427 | 32,494 |
| 32 | 23,228 | 23,059 | 23,094 | 22,927 |

The 16-slot V2b saving is 933 loads (2.79%). This policy was developed after seeing the first replay. Verify on fresh traces before integrating it. Runtime bookkeeping cost is unmeasured.
