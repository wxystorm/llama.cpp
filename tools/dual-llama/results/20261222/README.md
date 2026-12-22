# Mistral Small 3.2 24B Q6_K — dual-llama ShareGPT50 (2026-12-22)

Both runs completed 50/50 prompts with online chunk planning, legacy HTP mapping, two GPU banks, and tail coalescing disabled.

| Configuration | Layout | PASS | Mean prefill (tok/s) | Weighted prefill (tok/s) |
|---|---|---:|---:|---:|
| **Main: 4 cycles, 30G10P** | G6,P2,G6,P3,G6,P3,G6,P2,G6 | 50/50 | 181.703 | 208.408 |
| Comparison: 5 cycles, 32G8P | G5,P2,G5,P1,G6,P2,G5,P1,G5,P2,G6 | 50/50 | 157.634 | 178.660 |

Original request, calibration and summary files are preserved. The comparison changes both cycle count and placement.
