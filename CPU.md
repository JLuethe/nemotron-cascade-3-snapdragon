# Shuffled server trials

Seed 1. Median [min, max] across fresh server starts. 1 warm-up and 3 timed requests per start. Score is 512 / prompt rate + 128 / decode rate in seconds. Lower is better.

|Setting|n|Prompt tok/s|Decode tok/s|First token ms|Score s|Peak RSS GiB|
|---|---:|---:|---:|---:|---:|---:|
|baseline|5|106.02 [105.90, 106.56]|44.83 [44.68, 44.93]|4764.22 [4740.03, 4769.80]|7.68 [7.66, 7.69]|30.53 [30.53, 30.53]|
|ub256|5|104.22 [103.61, 104.57]|44.63 [44.44, 44.97]|4846.74 [4830.29, 4875.21]|7.79 [7.76, 7.80]|30.53 [27.94, 30.53]|
|no-repack|5|97.08 [96.89, 97.12]|44.60 [44.12, 44.84]|5203.26 [5201.08, 5213.11]|8.15 [8.13, 8.17]|23.30 [23.30, 23.30]|

## Paired score ratios

Geometric mean of same-round ratios with percentile 95% intervals from 10,000 paired bootstrap samples. A ratio below one favors the setting. Require at least five pairs and a full interval outside ±3%. Small samples are exploratory.

|Setting|Control|Pairs|Ratio [95% interval]|Result|
|---|---|---:|---:|---|
|ub256|baseline|5|1.013 [1.011, 1.016]|inconclusive|
|no-repack|baseline|5|1.061 [1.059, 1.063]|slower|

Peak RSS excludes some accelerator allocations. For zero-layer device settings the selected backend may still execute operations. Timings alone cannot establish which operations ran there.
