# V4 loss-screened expert projections

V2b is the control. For each of the 134 V3 sidecar candidates, compare IQ4_NL and Q5_0 reconstruction using actual routed activations. The full score is the reduction in squared output error including cross terms from the uncentered second moment. Compare it with the diagonal estimate in domain.csv. Split 64 sampled rows into 32 even calibration and 32 odd evaluation rows and use separate histories for each split.

All 134 passed the calibration filter. Rank up and down separately on summed full gain over histories 0–3. Measure the best two in each group against unchanged V2b one at a time. Require lower total negative log likelihood and improvement on at least two histories. All four passed over 370 calibration predictions, though each hurt at least one history. The shortlist limits how much this says about other experts.

With V3 captures, mixed sidecar and evaluator present, export H for the HexEngine lab and V1 for the original Cascade tree. Run from the project root on a reflink-capable filesystem.

```sh
bash research/v4/run.sh score
bash research/v4/loss.sh
bash research/v4/run.sh select
bash research/v4/run.sh build
bash research/v4/run.sh eval
```

The private two-file model needs its matching CPU module and CASCADE_MIXED=1. Never load base.data alone. Replaced regions are holes that read as zeros. The builder verifies holes and retained Q5_0 bytes before publication to the private folder. Net payload growth is 2,494,464 bytes excluding filesystem rounding and metadata. The original weights remain intact.

## Held-out outcome

On histories 4–7, 383 predictions with the [V3 protocol](../v3/README.md), V4 scored **19.333 perplexity**. Earlier controls scored V1 18.889, V2a 18.827, V2b 19.276, V3 19.227 and V3 adaptive 19.340. This fails the 18.8 target and regresses against the parent. Keep calibrated V2a. A matched calibration ablation on more text would help distinguish importance weighting from other build differences.

V4 produced four correct short answers at 9.92 tokens/s over 64 timed tokens on cores 0–1, 18,289,720 KiB peak RSS, 929 major faults and 277 mixed dispatches. This single run cannot establish a speed gain. Sampled peaks reached 55.4°C during selection and 52.7°C in evaluation.
