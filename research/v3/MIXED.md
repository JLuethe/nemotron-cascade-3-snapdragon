# Per-expert Cascade execution

The isolated b12973 module overlays 134 individual IQ4_NL projection matrices with independently quantized Q5_0 matrices from the BF16 source. Each expert keeps its original route ID. Up and down projections can be promoted separately. Both types consume Q8_0 activations. The patch bypasses tiled execution only on promoted routes and selects the Q5_0 row layout and CPU dot function for those chunks.

The [evaluation](mixed.json) counted 7,920 promoted calls and 148,572 unmodified routes across prompt evaluation and generation. Held-out perplexity rose from 19.2764 on V2b to 19.3397 with promotions. A lower weighted projection error did not predict lower language-model loss. First-line answers were still 4/4. Two-core generation was 9.69 tok/s vs 9.72. Do not replace V2b with this configuration.

Active weights increase by 83,564,544 bytes. The overlay consumes 459,604,992 extra disk bytes because V2b keeps all original matrices. This format needs the patched runtime. Use it with exactly the original V2b, no repacking, one context, and trusted local inputs only.

From the repository root use the V3 inputs, the matching b12973 build and environment described in README.md. Run promote.py under the external guard using the V1 Python environment, then bash research/v3/mixed-test.sh and python3 research/v3/mixed-summary.py. The overlay is verified against the generated checksum and selection before compilation. Keep it private. Use a fresh results directory for further tests.

For an independent dispatch control, bash research/v3/verify-mixed.sh reads the 128 contiguous Q5_0 experts in V3 layer 47 and routes them over V2b. It checks the original tensor digest and compares all four losses and answer strings. With 3,402 Q5_0 and 153,090 unmodified route selections, recovered perplexity and original V3 perplexity both measured 19.226541375262247. This verifies whole-bank recovery on the test histories. The adaptive selection uses different projections.
