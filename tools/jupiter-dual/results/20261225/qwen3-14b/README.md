# Qwen3-14B Q4_K_M - Jupiter Dual-llama baseline (2026-12-25)

ShareGPT50_short, all 50 formal requests completed. All 50 prompt names and
token counts match the historical Ours Qwen3-14B run. Intended configuration
from the experiment command: contiguous C16/G16/P8, four HTP sessions,
CUDA, max chunk 256, Jupiter offline DP, non-mmap. The supplied formal
console does not independently report placement, policy or hardware settings.

The supplied console output is archived in [console.txt](console.txt).
[console-requests.csv](console-requests.csv) transcribes only the recorded
prompt names, token counts, cuts and printed throughput values.
[summary-derived.csv](summary-derived.csv) is calculated from the printed
throughput values (3 decimal places). The weighted throughput is approximate,
using sum(tokens) / sum(tokens / printed_tps). No native requests.csv,
summary.csv, absolute per-request timestamps, or calibration files were supplied;
none are reconstructed as original measurements.

| Group | Requests | Tokens | Mean Prefill (tok/s) | Weighted Prefill (tok/s, approx.) |
|---|---:|---:|---:|---:|
| all | 50 | 27417 | 384.497 | 453.606 |
| 0 | 10 | 911 | 221.682 | 223.719 |
| 128 | 10 | 2040 | 316.988 | 318.339 |
| 256 | 10 | 3283 | 367.129 | 369.252 |
| 512 | 10 | 8032 | 489.128 | 492.002 |
| 1024 | 10 | 13151 | 527.558 | 531.442 |

Each reported cut list sums to its prompt token count, uses at most eight
chunks, and has no chunk larger than 256 tokens. The reported suite elapsed
time is 217.577 s, not the sum of formal Prefill latencies. The approximate
sum of formal Prefill times is 60.442 s.

Original runner CSVs and calibration logs can be added later to retain
exact timings, actual placement, and profile provenance.
