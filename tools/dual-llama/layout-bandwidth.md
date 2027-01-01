# Offline layout planning for the bandwidth experiment

The current Full Dual-llama runtime takes a fixed layout and picks XG/XP for
each request. This optional tool first uses two live calibrations to search
different placements for the 64-layer Qwen3-32B model. It does not start
formal requests or change the runtime. Use the same search bounds and
representative lengths at every bandwidth.

## Build (PC)

From the experimental branch, in the repository root:

```powershell
cmake --build build-dual-cuda --config Release --target llama-dual-layout-plan
```

This standalone executable uses the existing Full Dual-llama DAG scorer.
It does not need a CUDA device to score candidates. Keep the existing
working PC and phone llama-dual executables for live calibration.

## Profile at each bandwidth

Apply the desired bidirectional bandwidth restriction, then check actual
PC-to-phone and phone-to-PC transfer rates. Keep it unchanged through
calibration, layout selection and formal measurement. Never replay the
1000 Mbps network profile at 300 or 500 Mbps.

For the two pilot runs use the following layouts (GPU/phone layers add to 64):

| Pilot | Layout | GPU | Phone |
| --- | --- | ---: | ---: |
| A | G8,P1,G6,P2,G8,P5,G6,P12,G8,G8 | 44 | 20 |
| B | G8,G8,G8,G8,G8,P16,G8 | 48 | 16 |

If the 20-layer phone pilot fails for memory reasons, use A =
`G8,P1,G6,P2,G8,P5,G6,P8,G6,G6,G8` (48/16) instead, and restrict
**all bandwidths** to a common 16-layer phone cap. Keep the legacy HTP
mapping, four sessions and window 16 on the phone. Use the same mapping
for the pilots and final sweep. For each pilot, launch the existing
phone executable with its exact layout, for example (Termux, from the
working directory with DSP libraries configured):

```sh
export LLAMA_DUAL_HTP_MAPPING=legacy
export LLAMA_DUAL_WINDOW=16
export LLAMA_DUAL_COALESCE_TAIL=0
export GGML_HEXAGON_NDEV=4
./llama-dual cycle-phone-sweep "$HOME/models/Qwen3-32B-Q4_K_M.gguf" G8,P1,G6,P2,G8,P5,G6,P12,G8,G8 0.0.0.0 50052 6 4
```

PC example for pilot A at 300 Mbps:

```powershell
python .\tools\dual-llama\run_all50.py pc `
    --exe .\build-dual-cuda\bin\Release\llama-dual.exe `
    --model E:\llama\models\Qwen3-32B-Q4_K_M.gguf `
    --prompts E:\llama\datasets\sharegpt\sharegpt50_short `
    --layout G8,P1,G6,P2,G8,P5,G6,P12,G8,G8 `
    --ip 10.28.19.233 --port 50052 --backend cuda `
    --threads 8 --banks 2 --resident 1 --window 16 `
    --runtime-ablation full --planner --limit 1 --delay 0 `
    --out out\bw300-profile-a
```

Repeat with layout B on both ends and output `out\bw300-profile-b`.
Use the current phone IP. Both runs must finish the live profiling and
one longest-prompt pilot. Neither pilot is a formal experimental result.

## Search and inspect

```powershell
python .\tools\dual-llama\run_layout_plan.py `
    --exe .\build-dual-cuda\bin\Release\llama-dual-layout-plan.exe `
    --profile-dirs out\bw300-profile-a out\bw300-profile-b `
    --bandwidth-mbps 300 --phone-min 8 --phone-max 20 `
    --out out\bw300-layout-plan
```

Use `--phone-max 16` with the fallback pilot. The nominal bandwidth is
metadata; the scorer consumes actual measured frame-transfer times.
Outputs include a ranked candidate table, a predicted optimum for
each Cycle count, the selected layout, representative-request XG/XP,
and profiling provenance. Stop after the SELECTED line. Revalidate the
selected layout on both devices before starting a fresh formal 50-request
sweep using the exact selected layout and live per-request chunk planning.

## Offline imbalance screening

By default (`--layout-screen balance`), the Python layout search performs
a cheap workload-based screening before passing retained layouts to the
unchanged C++ DAG scorer. Neither the phone executable nor the per-request
chunk planner needs rebuilding for this change.

For a candidate layout L with k phone regions, a representative prompt
length N and a legal pair of chunk widths (XG, XP), estimate:

- G: sum of all GPU-region compute times over the GPU chunks.
- P: sum of all phone-region compute times over the phone chunks.
- T: k times the sum of measured transfer times over the phone chunks,
  for one direction (the profile assumes symmetric transfers).
- R: sum of GPU-region refill times excluding the two initially loaded banks.

Chunk costs include the final partial chunk and use the existing profile
interpolation and tail-coalescing rule. The imbalance proxy is
`E = abs((G+T)-(P+T)) / max(G+T,P+T)`. The absolute workload proxy is
`W = max(G,P,T,R)`, reflecting the two independent TCP directions and
GPU refill lane. For each N take the minimum E and minimum W over the
legal chunk grid (independently), then average over the representative
lengths. These are screening heuristics, not simulated makespans or a
guarantee of the optimal layout.

For each feasible Cycle count separately, rank by E (ties by W and layout)
and retain candidates with E <= min(E)+0.08, with a floor of 8 and a cap
of 64 candidates (or fewer if unavailable). Add up to two lowest-W layouts
outside the retained set, so an absolutely fast but imbalanced layout is
not automatically discarded. All retained layouts then get the complete
original DAG chunk search. The final objective remains mean predicted
Prefill latency, not E.

Use `--balance-margin`, `--balance-min`, `--balance-max` and
`--work-anchors` to adjust the screening budget. For an ablation, reuse
the same live profiles, representative lengths and search bounds with
distinct output directories:

| Mode | Meaning |
| --- | --- |
| `--layout-screen balance` | Full imbalance screening and work anchors |
| `--layout-screen none` | Original DAG search over every generated legal layout |
| `--layout-screen work` | Select by W alone, matching the number of layouts retained by balance separately for each Cycle count |

The work-only mode still computes E to derive the matched candidate budget;
its timing includes this overhead. It isolates the selection criterion,
whereas none measures the effect of screening on DAG search cost and
prediction quality. It is possible for the unfiltered search to find a
better predicted layout than either screened search.

`layout-screening.csv` records the proxy scores (blank in none mode),
selection and reason for every generated layout. `planning-config.json`
and `layout-plan.json` record generated and scored candidate counts by
Cycle. `candidate-predictions.csv` and `layout-ranking.csv` contain
only DAG-scored layouts. `layout-plan.json` includes `prepare_ms`,
`screening_ms`, `dag_ms`, and `dag_chunk_evaluations`. Its
`search_ms` now measures overall offline planning through final ranking
(excluding the live pilots); previous versions reported only DAG time.

## Scope and limitations

- Searches 1–6 phone regions (Cycles), variable total phone/GPU layer
  counts, adjacent GPU windows, and a bounded family of near-balanced
  layouts, not all possible partitions. First and last GPU windows are
  fixed to the profiled 8-layer sizes. The historical Full layout is
  considered when within bounds.
- Exact-region timings from the pilots are pooled by device, depth,
  chunk width and endpoint role. New depths are linearly interpolated
  (below the minimum sampled depth, the smallest measured cost is used).
  No extrapolation beyond the largest measured depth is allowed.
- A measured per-session layer-count envelope limits candidates, but
  it is not a proof of HTP/GPU memory feasibility. Confirm the chosen
  layout with a live trial. Session count and mapping are user-supplied.
- Objective: mean predicted Prefill makespan over representative
  token lengths 92, 189, 335, 830 and 1250, one per prompt group.
  No formal throughput is claimed by the offline prediction.
- Keep the same layout search space, coalescing setting, profiling
  procedure and representative lengths across bandwidths. Historical
  unrestricted-bandwidth results may be reused as a measured reference
  if conditions match, but are not a new layout-search result unless
  the same search is run at that bandwidth.

Regression test (standalone executable built first):

```powershell
python .\tools\dual-llama\test_layout_plan.py .\build-dual-cuda\bin\Release\llama-dual-layout-plan.exe
```

### Pipeline lower bounds and Drain-First

Rebuild both PC targets (llama-dual and llama-dual-layout-plan). Use fresh
output directories. No phone protocol or runtime changes are needed.

* `--layout-screen bound` considers all generated layouts. It keeps a separate
  incumbent sum of predicted milliseconds per Cycle count. For a layout,
  exact minima for visited lengths plus the minimum lower bound at the
  current length and zero for unvisited lengths certify rejection. Scores
  within tolerance still compete on the normal secondary keys. A rejected
  layout has one CSV row with only layout, tried, pruned and layout_bound_ms
  (a mean lower bound). It has no ranking entry. Use `--layout-screen none`
  for complete rankings. The default balance screen remains heuristic.
* In dual Full, select the oldest claimable GPU region, then token offset.
  A blocked older Bank does not block other ready GPU work. The phone and
  link queues are unchanged. Chunk pruning uses the best score so far.
* For each chunk pair the graph includes KV order, actual tail lengths,
  physical FP32 frames with all consumers, and Bank reuse from the last
  chunk of GPU region i to the first of i+2 through its refill. The first
  two Banks are warm. The model assumes independent directions, a single
  refill lane, and profiled durations. Let h and q be longest mandatory
  durations before and after each operation, excluding its own time.
  The first operation on lane r starts no earlier than min h, the last
  leaves at least min q, and all its work W is serial. The bound is the
  maximum of the mandatory critical path and max_r(min h + W + min q).
  This bounds simulated makespan, not device measurements.
* In run_all50.py, use `--planner-ablation serial-sum`, `resource-bound`,
  `pipeline-bound` or `full` with the same profiles and tail settings.
  The first three score exact work, maximum lane work, or the combined
  bound without event scheduling. Legacy wo-dag keeps fractional costs.
  Full writes predicted CYCLE_DAG metrics to the PC log. Fill and drain
  refer to first and last phone compute. Pairwise overlaps can intersect.
  Weight exposed is summed local readiness delay, not critical path cost.
  Drain overrides count choices differing from the first claimable entry.
* CPU regressions: run test_layout_plan.py and test_dual_bounds.py with
  the path to the rebuilt layout executable as their only argument.
