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

## Predicting requests without copying expert weights

Use the V1 Python environment to run research/v4/predict.py with the same eight V3 histories. The [counts](predictions.json) are teacher-forced replay. Histories 0–3 fit six-to-one predictions per destination layer using conditional counts shrunk toward marginal selection rates with eight pseudo-observations. Evaluate on histories 4–7 without online updates.

| Prediction | Observations | Most frequent expert hit | Conditional hit | Hits after score ≥0.2 |
|---|---:|---:|---:|---:|
| Same layer at next token | 8,809 | 2,056 | 2,992 | 2,947 / 8,322 |
| Next routed layer at same token | 8,514 | 2,030 | 3,075 | 3,056 / 8,316 |

Consecutive tokens shared 1.91 of six experts per layer on average. Numeric IDs across layers have different weights, so overlapping layer IDs do not imply memory reuse. The score cutoff still wastes most predictions. Avoid whole-expert prefetch.

A simulated greedy layout paired experts often selected together. Fully selected pairs rose from 1,076 in native order to 4,329. This measures potential locality only. No model was reordered or timed. A more selective strategy could schedule the most likely worker first and measure stall events with and without bounded cache-line reads.

## V2a calibration ablation

The [paired replay](calibration.csv) decodes the actual IQ4_NL blocks from V2a and V2b, with a BF16 weight reference. The same 32 odd sampled rows per expert projection, routes and activations are used in both cases. The subset covers 134 V3 candidates, so results cannot be extrapolated to all experts. Positive percentages indicate higher summed squared error for V2a relative to V2b.

| Projection | Candidates | Weight error | Output error | Output error by held-out history |
|---|---:|---:|---:|---|
| Up |95|−0.97%|−13.99%|−14.42%, −12.66%, −17.70%, −10.98%|
| Down |39|+17.40%|−5.79%|−4.21%, −17.78%, −5.42%, −4.60%|

The calibrated down matrices moved further from the BF16 weights on average yet produced closer outputs for these activations. This supports activation-aware screening. It does not prove which matrices caused V2a's lower full-model perplexity. The selection rule still needs validation with actual language-model loss.

With the original volatile V2a and V3 captures present, run the following. Peak 48.0°C.

```sh
OPENBLAS_NUM_THREADS=1 bash "$O/probe-guard.sh" taskset -c 0 "$V1/.venv/bin/python" research/v4/calibration.py >results/v4/calibration.tmp
test "$(wc -l <results/v4/calibration.tmp)" = 537 && cp results/v4/calibration.tmp research/v4/calibration.csv
python3 research/v4/calibration-report.py
```

## Budget and loss stability

The previous evaluation already produced a private V4 using V2b and mixed expert weights. To screen a new allocation, run `python3 research/v4/budget.py` from the project root under the lab guard. It enumerates all subsets of the four measured candidates under caps from zero through four promotions at 623,616 bytes each. The score is a sum of single-slot NLL deltas. No joint inference is implied.

The [calibration history exclusions](budget.csv) fit each policy on three of four histories and record the additive prediction on the omitted one. With a two-slot cap, minimizing total training loss gave −0.722 summed NLL across folds. Minimizing worst training-history loss gave +0.612. Even the total-loss rule regressed by +0.612 on history 0. The original shortlist used all calibration histories. These folds measure instability within that shortlist and cannot serve as independent validation. Layer 47 expert 119 appears twice, in slots 84 (up) and 70 (down). Interactions between those two promotions are especially important to measure.

The independent single-slot evaluator freezes the original list and runs each perturbation against unmodified V2b on histories 4–7. It requires the original probe library in results/v4/probe and matching mixed payload in results/v3/mixed. Run `bash research/v4/heldout.sh FRESH_ABSOLUTE_DIRECTORY` under the same lab environment after resolving memory pressure. The initial build passed, but system memory PSI reached 11.6% before the first loss record, so the guard stopped the process at a sampled peak of 48.2°C. There were no OOM kills. No automatic retry or new held-out result. The earlier 19.333 perplexity measures the combined configuration only.

## Does projection ranking transfer across histories?

Run `python3 research/v4/rank-transfer.py` on the archived domain.csv. For each projection, rank slots on histories 0–3 by summed diagonal gain, summed full gain, or the median of each slot's share of the history's absolute full gains. Score the chosen slots using summed full gains on histories 4–7. Larger means more squared projection error removed relative to V2b.

At two promotions per side the [replay](rank-transfer.csv) selects up slots 22 and 115 and down slots 69 and 53 by median share. Up gain increases from 62.47 with summed full ranking to 74.56. Down gain increases from 0.52 to 38.44, with 21.92 from history 7 alone. Gains from different projection types have different scales. The same histories have been inspected previously, so these are exploratory results. Freeze the new shortlist before measuring independent model loss and check interactions between promotions. No weights were changed.
