# Shuffled server trials

Seed 19 (rounds 1–5), 31 (rounds 6–7). Median [min, max] across fresh server starts. 1 warm-up and 3 timed requests per start. Score is 512 / prompt rate + 128 / decode rate in seconds. Lower is better.

|Setting|n|Prompt tok/s|Decode tok/s|First token ms|Score s|Peak RSS GiB|
|---|---:|---:|---:|---:|---:|---:|
|native|6|105.06 [104.43, 105.90]|44.58 [44.40, 44.76]|4808.19 [4769.79, 4837.42]|7.74 [7.70, 7.78]|30.45 [27.98, 30.51]|
|vulkan-cpu|7|101.54 [100.78, 103.89]|44.50 [43.99, 44.85]|4974.55 [4861.87, 5012.35]|7.94 [7.78, 7.98]|30.52 [30.46, 30.54]|
|htp-cpu|6|126.80 [124.83, 128.66]|46.49 [45.41, 46.98]|3984.05 [3927.29, 4048.87]|6.78 [6.74, 6.92]|30.49 [29.64, 30.53]|
|pinned-cpu|7|105.28 [104.89, 106.12]|44.54 [43.83, 44.87]|4797.75 [4759.87, 4816.17]|7.75 [7.69, 7.79]|30.52 [30.37, 30.54]|
|htp-cpu-mixed|7|340.83 [338.80, 351.16]|44.72 [44.29, 45.32]|1482.74 [1439.70, 1493.68]|4.36 [4.31, 4.39]|31.51 [28.07, 34.04]|

## Paired score ratios

Geometric mean of same-round ratios with percentile 95% intervals from 10,000 paired bootstrap samples. A ratio below one favors the setting. Require at least five pairs and a full interval outside ±3%. Small samples are exploratory.

|Setting|Control|Pairs|Ratio [95% interval]|Result|
|---|---|---:|---:|---|
|vulkan-cpu|native|6|1.022 [1.014, 1.027]|inconclusive|
|htp-cpu|native|5|0.880 [0.874, 0.886]|faster|
|pinned-cpu|native|6|0.999 [0.995, 1.002]|inconclusive|
|htp-cpu-mixed|htp-cpu|6|0.640 [0.635, 0.645]|faster|

Peak RSS excludes some accelerator allocations. For zero-layer device settings the selected backend may still execute operations. Timings alone cannot establish which operations ran there.

Two supplemental rounds used a longer readiness timeout after one native and one HTP CPU-only load timed out. The Snapdragon release binary is labeled htp-cpu but used --device none and zero layers. The mixed row is compared directly to Q4_K_M on that binary. The score excludes model load time and output correctness.
