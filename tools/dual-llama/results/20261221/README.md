# Dual-llama ShareGPT50 results (2026-12-21)

Both PC and phone run llama.cpp; fixed layouts with online chunk planning.
Both models completed all 50 prompts (per-request completion records).

| Model | Layout | PASS | Mean prefill (tok/s) | Weighted prefill (tok/s) |
|---|---|---:|---:|---:|
| Qwen3-14B-Q4_K_M | G9,P1,G9,P1,G9,P1,G10 | 50/50 | 259.923 | 304.342 |
| Qwen3-32B-Q4_K_M | G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8 | 50/50 | 183.956 | 219.937 |

The 32B result was replaced on 2026-12-24 with a single 50-prompt Full DAG
matched-profile sweep, superseding the previous combined 20+30 reference.
CPU-resident weights, two Banks and no tail coalescing are retained.
All 50 selected XG/XP pairs match the previous reference. See the
[matched w/o DAG result](../20261223/32b-planner-ablations/README.md).

The original requests.csv and summary.csv supplied after the initial
console transcription provide exact recorded Prefill times, per-request
Bank wait, cumulative load, preload-plus-Prefill time and first token IDs. The calibration
summary retains the two historical recorded-profile source runs; the
new sweep's live warmup calibration timing was not supplied. Previous
data remain in Git history.
