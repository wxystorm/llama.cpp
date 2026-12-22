# Dual-llama ShareGPT50 results (2026-12-21)

Both PC and phone run llama.cpp; fixed layouts with online chunk planning.
Both models passed verification and completed all 50 prompts.

| Model | Layout | PASS | Mean prefill (tok/s) | Weighted prefill (tok/s) |
|---|---|---:|---:|---:|
| Qwen3-14B-Q4_K_M | G9,P1,G9,P1,G9,P1,G10 | 50/50 | 259.923 | 304.342 |
| Qwen3-32B-Q4_K_M | G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8 | 50/50 | 175.329 | 206.281 |

The 32B result was updated on 2026-12-22 after optimizing CPU-resident Bank weight loading. Tail coalescing remains disabled. The request table retains source identifiers; prefill times are derived from the reported throughput rounded to three decimal places, and unavailable detailed timing counters are left blank. The calibration summary records the available measurements. Separate P3/P4 diagnostics are not included.
