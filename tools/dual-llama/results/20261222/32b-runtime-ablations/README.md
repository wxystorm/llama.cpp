# 32B dual-llama Runtime ablations (2026-12-22)

Qwen3-32B-Q4_K_M, ShareGPT50_short (50 prompts, 27,417 tokens).
PC and phone both run llama.cpp. CPU-resident weights, two GPU Banks,
Bank reuse enabled, legacy HTP mapping, and tail coalescing disabled.
Full Cycle reference: [requests.csv](../../20261221/qwen3-32b/requests.csv)
and [summary.csv](../../20261221/qwen3-32b/summary.csv).

- w/o Multi-Cycle: logical G40/P16/G8, physical G8,G8,G8,G8,G8,P16,G8.
  Retains Bank streaming, asynchronous prefetch and Drain-First. Live
  calibration and DAG Chunk selection; 50/50 PASS.
- w/o Async Prefetch: identical Full Cycle layer layout
  G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8; same actual XG/XP per prompt,
  synchronous demand refills instead of background prefetch; two Banks
  and Drain-First retained. All 50 request completions were supplied;
  final sweep footer was not included in the supplied console excerpt.

## Weighted Prefill throughput (tok/s)

| Group | Full Cycle | w/o Multi-Cycle | w/o Async Prefetch |
|---|---:|---:|---:|
| all | 206.281 | 158.720 | 159.181 |
| 0 | 65.769 | 50.585 | 48.655 |
| 128 | 120.184 | 97.370 | 91.797 |
| 256 | 179.729 | 132.761 | 114.836 |
| 512 | 244.840 | 181.318 | 196.918 |
| 1024 | 257.791 | 203.101 | 212.407 |

Results are transcribed from the supplied per-request console output;
prefill times are reconstructed from the token counts and throughput
rounded to three decimals. Unreported planner fields are blank for
replay, and no unavailable timing counters are fabricated. Weighted
throughput is total tokens divided by total Prefill time. The table
excludes Planner overhead, matching the Full Cycle reference.
