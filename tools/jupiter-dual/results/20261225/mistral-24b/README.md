# Mistral Small 3.2 24B Q6_K — Jupiter Dual-llama baseline

ShareGPT50_short, 50/50 completed formal requests, 28,394 tokens. Archived 2026-12-25 from the earlier user-provided formal console log. All 50 reported cut lists sum to the corresponding prompt token counts.

| Group | Count | Tokens | Mean Prefill (tok/s) | Weighted Prefill (tok/s) |
|---|---:|---:|---:|---:|
| all | 50 | 28394 | 117.168 | 137.083 |
| 0 | 10 | 939 | 62.724 | 62.909 |
| 128 | 10 | 2127 | 105.214 | 103.932 |
| 256 | 10 | 3366 | 111.114 | 111.556 |
| 512 | 10 | 8329 | 148.864 | 149.743 |
| 1024 | 10 | 13633 | 157.926 | 158.629 |

Estimated total formal Prefill time: 207.129 s. Logged total suite elapsed time: 675.846 s (includes profiling and validation).

The CSV is reconstructed from the console output, not an original runner export. Prefill TPS and cuts are transcribed as reported (TPS rounded to three decimal places); prefill_ms is inferred as 1000 * prompt_n / prefill_tps, so weighted throughput and times are approximate. Layer allocation, head timing, and first token ID were not present in the supplied formal log and are left blank.
