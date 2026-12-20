# How much expert coverage does the calibration sample provide?

The [synthetic split](split-check.json) contains 128 records from four templates. Each of the 32 independent windows has four records with fresh state and ordinary BOS handling. The same token sequence is required on V1 and V2b. A layer–expert pair counts once for coverage regardless of how often that expert is selected. Each token selects six of 128 experts at each of 23 routed layers.

The new CPU probe option saves only the six expert IDs for each token and layer. The original probe captured post-activation values as well. For the first 153-token window all 2,944 V1 counts matched the earlier [activation capture](coverage.json). The reduced trace allows longer coverage checks without retaining hundreds of MiB per window. Both models use four CPU threads pinned to cores 0–3 with repacking disabled. Launch order alternates by window.

## Reproduction

Use the pinned V1 libraries from the original build. Set V1 to that checkout and H to the HexEngine lab. From the V2 checkout prepare the windows, build under the foreground guard and run the serial queue. The runner refuses to repeat unfinished launches. Inspect those by hand. A completed window has a validated .ok marker. The report validates the original logs again.

```sh
mkdir -p results/v2/routes
python3 research/v2/routes.py results/v2/routes
python3 "$H/scripts/guard.py" --seconds 45 --growth-gib 1 -- taskset -c 0 \
    c++ -O2 -std=c++17 -Wall -Wextra -Illama.cpp/include -Illama.cpp/ggml/include \
    research/v2/probe.cpp -L"$V1/build/bin" -Wl,-rpath,"$V1/build/bin" \
    -lllama -lggml-base -lggml -o results/v2/routes/probe
bash research/v2/routes.sh
python3 research/v2/route_report.py results/v2/routes
python3 research/v2/test_routes.py
```

The per-layer histogram bins count how often the two models select zero through six experts in common. Order within a selection is ignored. The shared fraction counts common choices divided by six per token and layer. Selection counts alone cannot estimate channel importance. Both models have quantized expert weights, so the coverage comparison cannot establish BF16 routing.

## Full synthetic split · 20 December 2026

[All 32 paired checkpoints and layer histograms](evidence/routes.json) passed validation. Peak sampled temperature was 53.9°C across 64 guarded launches. The counts below include previously unseen pairs in the low-count group.

| Records | Tokens | Selections per model | V1 unseen | V2b unseen | V1 fewer than 5 | V2b fewer than 5 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 153 | 21,114 | 502 | 492 | 1,633 | 1,640 |
| 16 | 611 | 84,318 | 313 | 298 | 698 | 699 |
| 32 | 1,227 | 169,326 | 240 | 225 | 475 | 474 |
| 64 | 2,465 | 340,170 | 196 | 177 | 361 | 360 |
| 96 | 3,692 | 509,496 | 160 | 158 | 321 | 319 |
| 128 | 4,936 | 681,168 | 140 | 141 | 283 | 287 |

Of 2,944 layer–expert pairs, 110 went unseen in both models. The selected sets shared 85.50% of their members and matched exactly 35.75% of the time. Neither model serves as a complete routing proxy for the other. Layer 24 alone missed 13 experts in V1 and 15 in V2b.

The last 64 records added only 56 newly observed V1 pairs and 36 V2b pairs. For V2a, diversify the text and measure BF16 coverage before using an importance matrix. The counts below five are descriptive. Five observations do not establish sufficient calibration.
