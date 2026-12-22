# Mistral Small 3.2 24B Q6_K — dual-llama ShareGPT50 (2026-12-22)

4 cycles, 30 GPU layers and 10 HTP layers. Online chunk planning, legacy HTP mapping, two GPU banks, tail coalescing disabled.

| Layout | PASS | Mean prefill (tok/s) | Weighted prefill (tok/s) |
|---|---:|---:|---:|
| G6,P2,G6,P3,G6,P3,G6,P2,G6 | 50/50 | 181.703 | 208.408 |

Original request, calibration and summary files are preserved.
