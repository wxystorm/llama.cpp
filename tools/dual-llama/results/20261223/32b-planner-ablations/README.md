# 32B dual-llama Planner ablations (2026-12-23)

Qwen3-32B-Q4_K_M, ShareGPT50_short (50 prompts, 27,417 tokens).
Full Cycle reference: [requests.csv](../../20261221/qwen3-32b/requests.csv)
and [summary.csv](../../20261221/qwen3-32b/summary.csv).

w/o Adaptive Chunk: Fixed-64 and Fixed-128, both 50/50 PASS.
Same Full Cycle layout (`G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8`),
two reusable Banks, asynchronous prefetch, Drain-First, CPU-resident
weights, legacy HTP mapping, and no tail coalescing. Each request uses
XG=XP=min(prompt tokens, fixed width); no calibration or dynamic search.

## Weighted Prefill throughput (tok/s)

| Group | Full Cycle | Fixed-64 | Fixed-128 |
|---|---:|---:|---:|
| all | 206.281 | 170.831 | 185.997 |
| 0 | 65.769 | 64.604 | 63.664 |
| 128 | 120.184 | 119.598 | 91.392 |
| 256 | 179.729 | 154.662 | 166.730 |
| 512 | 244.840 | 181.768 | 237.024 |
| 1024 | 257.791 | 205.746 | 229.924 |

Transcribed from console output. Prefill times are reconstructed from
reported throughput rounded to three decimals; unavailable counters are blank.
