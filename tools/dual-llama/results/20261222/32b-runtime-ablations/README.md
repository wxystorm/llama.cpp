# 32B dual-llama Runtime ablations (2026-12-22)

Qwen3-32B-Q4_K_M, ShareGPT50_short (50 prompts, 27,417 tokens).
PC and phone both run llama.cpp, using legacy HTP mapping and no tail coalescing.
Streaming modes use CPU-resident weights and two reusable GPU Banks.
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

- w/o GPU Weight Streaming (2026-12-23): Native GPG + Operator Offload,
  G40/P16/G8 (C39/G1/P16/G8), zero Banks, no mmap. Independent native
  calibration (8 samples, 53.748 s) and Chunk selection; 50/50 PASS.

The Full reference was refreshed on 2026-12-24 from a single matched-profile
sweep. Runtime ablations remain from earlier batches; all Full XG/XP pairs
are unchanged. Cross-batch comparisons may include runtime/network variation.

## Weighted Prefill throughput (tok/s)

| Group | Full Cycle | w/o Multi-Cycle | w/o Async Prefetch | w/o GPU Weight Streaming |
| --- | ---: | ---: | ---: | ---: |
| all | 219.937 | 158.720 | 159.181 | 118.502 |
| 0 | 63.581 | 50.585 | 48.655 | 41.991 |
| 128 | 128.578 | 97.370 | 91.797 | 73.683 |
| 256 | 180.001 | 132.761 | 114.836 | 100.312 |
| 512 | 266.712 | 181.318 | 196.918 | 138.086 |
| 1024 | 285.205 | 203.101 | 212.407 | 144.377 |

Results are transcribed from the supplied per-request console output;
prefill times are reconstructed from the token counts and throughput
rounded to three decimals. Unreported planner fields are blank for
replay, and no unavailable timing counters are fabricated. Weighted
throughput is total tokens divided by total Prefill time. The table
excludes Planner overhead, matching the Full Cycle reference.
