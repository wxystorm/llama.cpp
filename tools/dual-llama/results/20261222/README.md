# Mistral Small 3.2 24B Q6_K — dual-llama ShareGPT50 (2026-12-22)

**Reference update (2026-12-25):** The preferred 24B Full result is now the
[independent 5-Cycle run](../20261225/mistral-24b-c5/README.md)
(246.359 weighted tok/s). The data below remains the original 4-Cycle run
and is used unchanged for the [Cycle-count comparison](../20261225/24b-cycle-counts/README.md).
No composite or selectively replaced request timings are used.

4 cycles, 30 GPU layers and 10 HTP layers. Online chunk planning, legacy HTP mapping, two GPU banks, tail coalescing disabled.

| Layout | PASS | Mean prefill (tok/s) | Weighted prefill (tok/s) |
|---|---:|---:|---:|
| G6,P2,G6,P3,G6,P3,G6,P2,G6 | 50/50 | 181.703 | 208.408 |

Original request, calibration and summary files are preserved.
