# Mistral Small 3.2 24B Q6_K: fixed Cycle-count sweep

Archived 2026-12-25. ShareGPT50_short; 50/50 PASS and 28,394 tokens for
each layout, matched by prompt name and token count. All layouts use
30 GPU and 10 phone layers. The intended controls are Full Runtime, two
Banks, CPU-resident weights, independent DAG chunk planning and no tail
coalescing. Each configuration is a complete, independent 50-request
run; no merged or selectively replaced results are included.

The uploaded 2, 3 and 6 Cycle CSVs are stored verbatim. The new 5-Cycle
Full reference is linked rather than duplicated:
[requests.csv](../mistral-24b-c5/requests.csv),
[summary.csv](../mistral-24b-c5/summary.csv).
The 4-Cycle row uses the original 2026-12-22 independent run:
[requests.csv](../../20261222/mistral-24b-c4/requests.csv),
[summary.csv](../../20261222/mistral-24b-c4/summary.csv).
The historical 4-Cycle calibration is archived with that run.
New layout-specific calibration files and full Runtime traces were not
supplied. Network/VRAM comparability and the cause of measured
fluctuations cannot be independently verified from these CSVs.

## Weighted Prefill throughput (tok/s)

| Cycles | Layout | Actual | DAG predicted | Mean Prefill (ms) |
| ---: | --- | ---: | ---: | ---: |
| 2 | `G6,G6,P5,G6,P5,G6,G6` | 163.195 | 138.667 | 3479.755 |
| 3 | `G6,P3,G6,G6,P4,G6,P3,G6` | 159.478 | 151.085 | 3560.868 |
| 4 (historical) | `G6,P2,G6,P3,G6,P3,G6,P2,G6` | 208.408 | 202.840 | 2724.842 |
| 5 (Full reference) | `G5,P2,G5,P2,G5,P2,G5,P2,G5,P2,G5` | 246.359 | 224.368 | 2305.092 |
| 6 | `G5,P2,G4,P1,G4,P2,G4,P2,G4,P1,G4,P2,G5` | 218.851 | 219.954 | 2594.821 |

## Prompt groups (weighted tok/s)

| Group | 2 | 3 | 4 (historical) | 5 (Full) | 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 58.140 | 51.867 | 41.594 | 63.419 | 57.379 |
| 128 | 128.292 | 145.290 | 100.165 | 149.920 | 144.164 |
| 256 | 105.633 | 147.685 | 150.406 | 213.862 | 187.927 |
| 512 | 181.725 | 178.736 | 287.298 | 296.877 | 255.930 |
| 1024 | 214.491 | 179.597 | 332.013 | 321.032 | 283.037 |

## Runtime diagnostics

| Cycles | GPU windows | Mean load sum (ms) | Mean Bank wait (ms) | Bank wait / Prefill | Heterogeneous prompts | Mean Planner (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5 | 2125.875 | 284.786 | 8.18% | 18 | 1.410 |
| 3 | 5 | 2543.313 | 332.063 | 9.33% | 27 | 1.709 |
| 4 | 5 | 3186.440 | 774.413 | 28.42% | 11 | 1.922 |
| 5 | 6 | 1815.357 | 192.198 | 8.34% | 2 | 2.287 |
| 6 | 7 | 1694.118 | 144.120 | 5.55% | 1 | 2.754 |

5-Cycle has the highest measured weighted throughput among these runs.
The comparison is provisional with respect to cross-run conditions.
The 3-Cycle first request (1875 tokens) was notably slow (97.549 tok/s);
it remains included. Load sum is cumulative recorded load, not exposed
load on the critical path. Bank wait is a recorded stall metric, not
proof of the cause of differences.

Derived metrics are in [comparison.csv](comparison.csv), computed from
original request timings. No timings are reconstructed from rounded
throughput values.
