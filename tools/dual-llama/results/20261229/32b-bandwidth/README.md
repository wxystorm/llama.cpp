# Qwen3-32B bandwidth experiment (Dual-llama)

ShareGPT 50 prompts, ten per nominal length group. GPU windows are
separate from logical cross-device Cycles; a Cycle is counted by each
phone region. All layouts have 64 Transformer layers.

| Nominal bandwidth (Mbps) | Cycles | GPU layers | Phone layers | Mean Prefill (tokens/s) |
|---:|---:|---:|---:|---:|
| 200 | 2 | 47 | 17 | 145.66 |
| 500 | 4 | 48 | 16 | 177.68 |
| 1000 (historical reference) | 5 | 48 | 16 | 184.76 |

## Data

- `comparison.csv`: overall mean throughput, layer placement, Cycle count,
  average XG/XP, and online planner cost.
- `group-summary.csv`: ten-prompt arithmetic means for each group.
- `200mbps/` and `500mbps/`: submitted PC console output (normalized line
  endings), extracted request completions, and group summaries.
- `layout-search-200mbps.csv`: best predicted candidate per Cycle count,
  transcribed from the reported search (2256 candidates, offline search
  24326.9 ms). These predictions are **not** measured throughput.

The 200 Mbps results retain the originally selected 2-Cycle layout.
The user corrected the lowest-bandwidth experimental condition from 300 Mbps
to 200 Mbps after the original upload. The original console paths and
search invocation used the historical `bw300` / 300 Mbps label; the
offline scorer consumed measured frame-transfer times, not that nominal
label. The data, selected layout, and predictions are unchanged.
The later proposed 3-Cycle re-test is not included. The 500 Mbps layout
is the user-reported final Planner selection. No candidate-level
500 Mbps prediction table was supplied.

## Provenance and measurement scope

Both new runs use the Full runtime, CUDA, 2 banks, CPU-resident weights,
window 16, 4 HTP sessions, and live request-level chunk planning
(without replay or tail coalescing, based on the supplied run commands).
The 200 Mbps console contains the Full runtime header and PASS 50/50;
the 500 Mbps excerpt contains all 50 unique completion records, but
not the initial runtime header or the terminal PASS summary. Its first
CYCLE_SELECT line is missing: unknown prediction/tried/requested-width
fields are deliberately blank. `prefill_ms_estimated` is derived from
token count and the rounded console throughput, not a raw timing field.
The original requests.csv and profile.jsonl from the two new runs
were not supplied.

The nominal 1000 Mbps reference reuses the existing
[Full 32B requests](../../20261221/qwen3-32b/requests.csv)
(blob `2ac3c4a75d6a42d92af9cc9fc7c5618bce44ebea`), not a fresh layout
search at this bandwidth. The user supplied a retest mean of 67.38
tokens/s for group 0 on 2026-12-29. The original group-0 mean of
63.3816 and original overall mean of 183.95602 are preserved in
`raw_mean_tps`; `mean_tps` uses the retest group mean and averages five
equally sized groups to obtain 184.7557 overall. Other historical
metrics remain from the original per-request data. No per-request
retest values were supplied or synthesized.

All throughput averages are unweighted arithmetic means of individual
request throughputs (or the user-supplied group mean as noted above).
Nominal restriction rates are not independently verified effective
link rates. The 200 Mbps offline search reported link-time variation
between the two pilot profiles. Actual network profiling logs are
needed to quantify that variation. The measured results do not
establish that each predicted placement is globally or empirically optimal.
