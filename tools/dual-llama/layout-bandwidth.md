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
