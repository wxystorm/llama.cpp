# Qwen3-32B Q4_K_M — Jupiter Dual-llama baseline

ShareGPT50_short, 50/50 completed formal requests, 27,417 tokens. Archived 2026-12-25 from the earlier user-provided formal console log. All 50 reported cut lists sum to the corresponding prompt token counts.

| Group | Count | Tokens | Mean Prefill (tok/s) | Weighted Prefill (tok/s) |
|---|---:|---:|---:|---:|
| all | 50 | 27417 | 88.972 | 100.765 |
| 0 | 10 | 911 | 55.817 | 56.309 |
| 128 | 10 | 2040 | 84.575 | 85.106 |
| 256 | 10 | 3283 | 89.115 | 89.692 |
| 512 | 10 | 8032 | 105.004 | 104.837 |
| 1024 | 10 | 13151 | 110.348 | 110.771 |

Estimated total formal Prefill time: 272.088 s. Logged total suite elapsed time: 823.825 s (includes profiling and validation).

The CSV is reconstructed from the console output, not an original runner export. Prefill TPS and cuts are transcribed as reported (TPS rounded to three decimal places); prefill_ms is inferred as 1000 * prompt_n / prefill_tps, so weighted throughput and times are approximate. Layer allocation, head timing, and first token ID were not present in the supplied formal log and are left blank.
