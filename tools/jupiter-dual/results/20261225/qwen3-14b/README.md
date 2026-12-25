# Qwen3-14B Q4_K_M - Jupiter Dual-llama baseline (2026-12-25)

ShareGPT50_short, 50/50 PASS, 27,417 tokens. Contiguous layer placement:
C16/G16/P8 (16 PC CPU, 16 PC GPU, 8 phone layers).
Policy: `jupiter-offline-dp`.

| Group | PASS | Tokens | Mean Prefill (tok/s) | Weighted Prefill (tok/s) |
|---|---:|---:|---:|---:|
| all | 50 | 27417 | 312.087 | 363.320 |
| 0 | 10 | 911 | 176.053 | 177.511 |
| 128 | 10 | 2040 | 288.423 | 290.138 |
| 256 | 10 | 3283 | 294.876 | 296.438 |
| 512 | 10 | 8032 | 388.762 | 391.821 |
| 1024 | 10 | 13151 | 412.318 | 414.528 |

Total formal Prefill time: 75.46238 s.
The original runner [requests.csv](requests.csv) and [summary.csv](summary.csv)
are retained verbatim. All 50 prompt names and token counts match the Ours
14B reference, and each cut list sums to its prompt token count.
