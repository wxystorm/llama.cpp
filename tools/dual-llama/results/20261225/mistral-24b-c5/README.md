# Mistral Small 3.2 24B Q6_K - current Full reference

Archived 2026-12-25. New 5-Cycle configuration:
`G5,P2,G5,P2,G5,P2,G5,P2,G5,P2,G5` (30 GPU layers, 10 phone layers, 6 physical GPU windows).
ShareGPT50_short, 50/50 PASS, 28,394 tokens. Full runtime, live DAG
planning, two GPU Banks, CPU-resident weights; no tail coalescing
in the experiment configuration.

| Layout | PASS | Mean prefill (tok/s) | Weighted prefill (tok/s) |
|---|---:|---:|---:|
| `G5,P2,G5,P2,G5,P2,G5,P2,G5,P2,G5` | 50/50 | 209.522 | 246.359 |

This is the preferred 24B Full reference. The original uploaded
[requests.csv](requests.csv) and [summary.csv](summary.csv) are retained
verbatim. Layout-specific profile.jsonl was not supplied; no profile
has been copied from the old 4-Cycle layout.

The original [2026-12-22 4-Cycle result](../../20261222/README.md) is retained
as a historical independent run, not overwritten. See the
[fixed Cycle-count comparison](../24b-cycle-counts/README.md).
