# Qwen3-32B Q4_K_M: fixed Cycle-count sweep (2026-12-24)

Provisional results: ShareGPT50_short; 50/50 PASS and 27,417 tokens for each
layout. The uploaded 2, 3, 4 and 6 Cycle request and summary CSVs are retained
verbatim. All five layouts use 48 GPU and 16 phone layers. The intended
experiment controls are Full Runtime, two Banks, CPU-resident weights,
independent DAG chunk planning and no tail coalescing. Runtime settings and
network comparability are not independently verified by these CSVs.

5 Cycle is the prior Full reference using recorded Long/Short calibration,
not a new same-batch live calibration. It is linked rather than duplicated:
[requests.csv](../../20261221/qwen3-32b/requests.csv),
[summary.csv](../../20261221/qwen3-32b/summary.csv). A fresh live-planned
5 Cycle run is still pending; do not treat the provisional comparison as
a fully controlled final experiment.

## Weighted Prefill throughput (tok/s)

| Cycles | Layout | Actual | DAG predicted | Mean Prefill (ms) |
| ---: | --- | ---: | ---: | ---: |
| 2 | `G8,G8,P8,G8,G8,P8,G8,G8` | 206.677 | 210.756 | 2653.127 |
| 3 | `G8,G8,P5,G8,P6,G8,P5,G8,G8` | 187.520 | 207.442 | 2924.169 |
| 4 | `G8,P4,G8,P4,G8,G8,P4,G8,P4,G8` | 184.892 | 183.052 | 2965.733 |
| 5 (reference) | `G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8` | 219.937 | 211.621 | 2493.170 |
| 6 | `G7,P3,G7,P2,G7,P3,G7,P3,G7,P2,G7,P3,G6` | 179.912 | 163.391 | 3047.820 |

## Prompt groups (weighted tok/s)

| Group | 2 | 3 | 4 | 5 (reference) | 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 63.760 | 65.340 | 53.781 | 63.581 | 49.936 |
| 128 | 118.266 | 129.082 | 93.305 | 128.578 | 108.007 |
| 256 | 170.235 | 172.311 | 147.686 | 180.001 | 148.390 |
| 512 | 250.497 | 198.828 | 220.734 | 266.712 | 222.556 |
| 1024 | 264.237 | 230.668 | 258.540 | 285.205 | 230.533 |

## Runtime diagnostics

| Cycles | GPU windows | Mean load sum (ms) | Mean Bank wait (ms) | Bank wait / Prefill | Heterogeneous prompts | Mean Planner (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6 | 2044.977 | 639.234 | 24.09% | 0 | 1.585 |
| 3 | 6 | 2365.843 | 470.178 | 16.08% | 0 | 1.948 |
| 4 | 6 | 2687.497 | 735.674 | 24.81% | 15 | 2.468 |
| 5 | 6 | 2176.863 | 338.029 | 13.56% | 5 | 2.211 |
| 6 | 7 | 2932.744 | 821.750 | 26.96% | 1 | 3.393 |

Actual and aggregate predicted throughput have the same provisional ranking:
5 > 2 > 3 > 4 > 6. Load sum is the recorded cumulative load metric, not
exposed load on the critical path. Bank wait is a recorded stall metric;
it does not establish why performance changed. PC/phone traces and
network calibration data for the uploaded sweeps were not provided.

Derived metrics are in [comparison.csv](comparison.csv); original timings
have not been reconstructed from rounded throughput.
