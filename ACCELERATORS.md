# Shuffled server trials

Seed 1. Median [min, max] across fresh server starts. 1 warm-up and 3 timed requests per start. Score is 512 / prompt rate + 128 / decode rate in seconds. Lower is better.

|Setting|n|Prompt tok/s|Decode tok/s|First token ms|Score s|Peak RSS GiB|
|---|---:|---:|---:|---:|---:|---:|
|native|4|105.62 [105.02, 106.35]|44.58 [44.34, 44.66]|4782.33 [4749.67, 4809.69]|7.72 [7.70, 7.74]|30.54 [30.53, 30.54]|
|vulkan-cpu|5|101.91 [101.17, 104.46]|44.74 [44.28, 44.87]|4956.40 [4835.50, 4992.91]|7.91 [7.76, 7.91]|30.55 [30.54, 30.56]|
|vulkan-ngl0|5|126.75 [124.75, 129.77]|31.17 [30.83, 31.27]|3985.13 [3893.88, 4049.09]|8.15 [8.08, 8.22]|0.43 [0.35, 0.44]|
|vulkan-no-op|5|92.76 [92.44, 93.10]|44.37 [44.30, 44.40]|5445.27 [5425.64, 5464.24]|8.40 [8.38, 8.43]|0.43 [0.36, 0.44]|
|vulkan-cpu-moe|5|131.46 [130.75, 131.68]|11.55 [11.02, 11.77]|3842.73 [3835.96, 3865.05]|14.99 [14.77, 15.51]|0.34 [0.25, 0.34]|
|htp-cpu|5|127.02 [126.26, 133.25]|46.46 [45.74, 46.87]|3980.21 [3793.70, 4002.06]|6.80 [6.57, 6.81]|30.54 [29.30, 30.55]|
|htp-ngl0|5|127.17 [126.60, 127.89]|19.72 [19.33, 20.30]|3972.43 [3949.83, 3990.30]|10.52 [10.35, 10.64]|23.21 [23.20, 23.21]|
|htp-no-op|5|127.74 [126.97, 128.22]|19.67 [19.50, 20.09]|3954.47 [3939.53, 3979.12]|10.52 [10.37, 10.58]|23.20 [23.20, 23.21]|
|htp-cpu-moe|0|—|—|—|—|—|
|pinned-cpu|5|105.39 [104.79, 111.21]|44.69 [44.11, 45.01]|4792.95 [4541.99, 4820.51]|7.73 [7.45, 7.75]|30.55 [30.55, 30.56]|
|pinned-ngl0|5|128.74 [125.51, 130.02]|31.34 [31.10, 31.45]|3923.53 [3884.95, 4024.70]|8.07 [8.02, 8.20]|0.44 [0.34, 0.45]|
|pinned-no-op|5|96.45 [96.21, 97.47]|44.37 [44.07, 44.78]|5237.07 [5182.51, 5249.95]|8.17 [8.14, 8.23]|0.44 [0.43, 0.44]|
|pinned-cpu-moe|5|132.44 [129.81, 132.64]|12.28 [11.46, 13.58]|3814.23 [3808.34, 3891.52]|14.31 [13.29, 15.11]|0.34 [0.27, 0.35]|

## Paired score ratios

Geometric mean of same-round ratios with percentile 95% intervals from 10,000 paired bootstrap samples. A ratio below one favors the setting. Require at least five pairs and a full interval outside ±3%. Small samples are exploratory.

|Setting|Control|Pairs|Ratio [95% interval]|Result|
|---|---|---:|---:|---|
|vulkan-cpu|native|4|1.024 [1.020, 1.027]|incomplete|
|vulkan-ngl0|vulkan-cpu|5|1.034 [1.024, 1.047]|inconclusive|
|vulkan-no-op|vulkan-ngl0|5|1.033 [1.027, 1.039]|inconclusive|
|vulkan-cpu-moe|vulkan-cpu|5|1.913 [1.876, 1.950]|slower|
|htp-cpu|native|4|0.874 [0.860, 0.882]|incomplete|
|htp-ngl0|htp-cpu|5|1.560 [1.548, 1.576]|slower|
|htp-no-op|htp-ngl0|5|0.999 [0.989, 1.010]|inconclusive|
|pinned-cpu|native|4|0.998 [0.987, 1.005]|incomplete|
|pinned-ngl0|pinned-cpu|5|1.058 [1.043, 1.078]|slower|
|pinned-no-op|pinned-ngl0|5|1.009 [1.003, 1.016]|inconclusive|
|pinned-cpu-moe|pinned-cpu|5|1.848 [1.762, 1.943]|slower|

Peak RSS excludes some accelerator allocations. For zero-layer device settings the selected backend may still execute operations. Timings alone cannot establish which operations ran there.

The HTP CPU-expert split failed the arithmetic check five times. A native CPU load timed out once. The paired table excludes failed trials.
