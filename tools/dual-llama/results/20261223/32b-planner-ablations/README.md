# 32B dual-llama Planner ablations (2026-12-23)

Qwen3-32B-Q4_K_M, ShareGPT50_short (50 prompts, 27,417 tokens).
Full Cycle reference: [requests.csv](../../20261221/qwen3-32b/requests.csv)
and [summary.csv](../../20261221/qwen3-32b/summary.csv).

w/o Adaptive Chunk: Fixed-64 and Fixed-128, both 50/50 PASS.
Same Full Cycle layout (`G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8`),
two reusable Banks, asynchronous prefetch, Drain-First, CPU-resident
weights, legacy HTP mapping, and no tail coalescing. Each request uses
XG=XP=min(prompt tokens, fixed width); no calibration or dynamic search.

w/o DAG (2026-12-24): identical Full Cycle Runtime and independent XG/XP
search, using linear sum scoring with no event simulation. Both new Full
DAG and w/o DAG sweeps replay the Long/Short profiles with tail coalescing
disabled and completed all 50 requests. All 50 recorded profile IDs match. Original request and summary CSV files
provide exact Prefill timings, candidate counts, requested/executed
widths, predicted times, Bank waits, cumulative load and first token IDs. Fixed-width results remain from earlier batches.

## Weighted Prefill throughput (tok/s)

| Group | Full Cycle | Fixed-64 | Fixed-128 | w/o DAG |
| --- | ---: | ---: | ---: | ---: |
| all | 219.937 | 170.831 | 185.997 | 201.846 |
| 0 | 63.581 | 64.604 | 63.664 | 55.689 |
| 128 | 128.578 | 119.598 | 91.392 | 107.287 |
| 256 | 180.001 | 154.662 | 166.730 | 151.367 |
| 512 | 266.712 | 181.768 | 237.024 | 249.402 |
| 1024 | 285.205 | 205.746 | 229.924 | 282.430 |

Fixed-width results were transcribed from console output; their Prefill
times are reconstructed from throughput rounded to three decimals.
Full DAG and w/o DAG use their original CSV timing records.

Matched Full vs w/o DAG: 219.937 vs 201.846 tok/s (+8.96%). Mean Planner time: 2.211 vs 0.050 ms.
Both original CSV files contain 50 PASS records; final sweep footers and detailed PC/phone traces were not supplied. Actual network comparability has not been independently verified.
