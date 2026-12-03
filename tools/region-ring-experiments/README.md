# Lightweight Region Ring prompt sweep

This runs each `prompt_N.txt` in the specified directory **once** in a fresh
`llama-completion` process, and saves everything to files. No Region/Chunk-level
logging is added to the hot path. Cumulative per-ubatch metrics are assembled after the worker DAG finishes, buffered in memory, and flushed at the final official performance report (not written to disk during device computation).

The current `tools/cli/llama-cli` entrypoint may be a **client**. Use the
local GGUF runner built from `tools/completion`:

```powershell
cmake --build build-tensor-v2 --config Release --target llama-completion
python .\tools\region-ring-experiments\run_prompt_sweep.py `
    --exe .\build-tensor-v2\bin\Release\llama-completion.exe `
    --model E:\llama\models\Qwen3-14B-Q4_K_M.gguf `
    --rpc 10.39.52.114:50052 `
    --prompt-dir D:\prima.cpp\prompts `
    --out .\experiment-results `
    --n-predict 32
```

For the shorter PowerShell entrypoint, use:

```powershell
.\tools\region-ring-experiments\run_prompt_sweep.ps1 `
    -Model "E:\llama\models\Qwen3-14B-Q4_K_M.gguf" `
    -Rpc "10.39.52.114:50052" `
    -PromptDir "D:\prima.cpp\prompts"
```

The wrapper defaults to `build-tensor-v2\bin\Release\llama-completion.exe`
and saves `summary.csv` under `region-ring-results`.

For a model-loading A/B comparison, add `-NoMmap` to the PowerShell
wrapper (or `--no-mmap` to the Python script) to pass `--no-mmap` to
`llama-completion.exe`. Without this switch, the runner retains its
normal mmap default. The selected mode is recorded in each case's
`config.json` and the `no_mmap` column in `summary.csv`.

### Automatic per-model Region Ring baseline

An unset `LLAMA_HYBRID_REGION_RING_LAYOUT` is now resolved **inside the
C++ model loader** from the actual GGUF layer count (not the model filename).
The 40-layer Dense baseline is `G4,C10,C2P1,P8,P2C1,G4,C7,P5`; the
48-layer MoE baseline remains `G4,C7,P5,G4,C7,P5,G3,C8,P5`. For other
depths of at least eight layers, a conservative valid G/C/P baseline is
generated with 2-4 cycles. Its structural validity does not guarantee
runtime memory feasibility or good performance; the measured Planner can
replace it with a better candidate.

The sweep **clears inherited** `LLAMA_HYBRID_REGION_RING_LAYOUT` so a
stale PowerShell override from a different model cannot contaminate runs.
An explicit `--force-layout` continues to control a Planner A/B candidate.

`-BaselineChunkTokens 64` is the default PowerShell setting and is
passed as `LLAMA_HYBRID_REGION_RING_CHUNK_TOKENS`. This is the common
fallback Region Ring Chunk size, **not** Batch, UBatch, or context. When
`apply-wide` applies a Plan, its `XC/XG/XP` take precedence.

Replace the model filename, executable path and RPC address as appropriate.
The Phone `ggml-rpc-server` must be running. Set `--streaming off` to
compare a non-streaming configuration. For a fixed-layout A/B test, use
`--force-layout "G6,C2,P4,G6,C2,P4,G6,C2,P4,G6,C2,P4"` together with
`--force-xc 32 --force-xg 64 --force-xp 128` (the example has 48 layers;
use a layout matching your model).

The CSV parser can be checked without a model or Phone:

```powershell
python .\tools\region-ring-experiments\test_prompt_sweep.py
```

A command preview is available with `--dry-run`. Every actual run loads its
model once, uses the planner selected for that input length (filename token
number is a hint), and generates up to 32 tokens by default. Context size
grows with the filename token hint; increase `--context-padding` if the
tokenizer produces more tokens than expected.

### APPLY_WIDE CPU-optional Cycle search (C=0)

After the existing three-device Uniform/Prefix/local refinement, APPLY_WIDE
also explores executable `G,[C],P` cycles with the CPU region omitted in
one or all cycles. GPU and Phone each retain a positive depth per cycle;
the final Region remains Phone. Examples for a 40-layer model:

- `G12,P2,G11,P2,G11,P2` (no CPU compute at all)
- `G11,C1,P2,G12,P2,G11,P1` (one CPU cycle, two without)

The search removes CPU Regions from diverse already-simulated layouts,
considering transfer of their layers either to GPU or to Phone, and adds
independent G/P uniform seeds so an all-CPU-free configuration can compete
without a lucky three-device starting point. Memory is checked first:
canonical streamed GPU weights on the PC, the two GPU Banks and KV, Phone
memory, and full boundary host buffers. At most **64** additional full DAG
simulations enter the ranking; no extra model inference or device profiling
is performed. For C-optional candidates the cheap E-style proxy uses only
active devices and actual boundary pairs, not the legacy fictitious G→C→P
links. Final ranking always uses complete DAG wall time.

A zero-length region is **never** a runtime Task. The selected layout omits
`C0` entirely. The APPLY_WIDE forced layout parser accepts an explicit
`C0` only as input spelling and normalizes it away. Other backend-zero
families (no GPU or no Phone) are not enabled by this first-stage search.
The existing G/C/P search and its detailed Prefix metrics are unchanged.

Offline source-only test (no model, RPC or CUDA needed):

```powershell
cl /nologo /std:c++17 /EHsc /I src /Fe:test_cpu_optional_planner.exe tools/region-ring-experiments/test_cpu_optional_planner.cpp
.\test_cpu_optional_planner.exe
```

Check `[REGION_RING_PLAN_CPU_OPTIONAL]` in the captured engine log for the
number of profiled and full-DAG-simulated C-optional candidates.

### APPLY_WIDE first-Cycle Chunk search (fine-grid E + fixed-X prefix)

The apply-wide first-Cycle search considers six variables:
(G,C,P,XG,XC,XP). Its Chunk candidate set for **each device** is:

    8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192

Chunks larger than the evaluated Prompt are not separately searched in this
first-Cycle pass. Layer compute and Prepare times for intermediate Chunk
sizes are interpolated from the Hybrid Profile; additional direct full-layer
probes at 24 and 48 tokens (and 96 on CUDA) improve that interpolation.

The existing minimax **E=max(e1,e2,e3)** remains the first-stage objective.
Its CPU/CUDA/Phone service terms are evaluated from cached per-device
Profile curves. The inter-device handoff terms explicitly account for
**overlapping absolute token intervals** for both producer and consumer X.
For example, G40 -> C24 incurs two intersections for the first G40
producer; any fixed transfer startup cost is charged for each simulated
overlap edge. The first-stage E handoff is a sum of those per-edge
estimated costs divided by Prompt tokens, consistent with the complete
event simulator's transfer model. These are estimates, not measured socket
timings; compare against real runs when evaluating performance.

The first-Cycle **E1(XG,XP)**, **E2(XC,XG)** and **E3(XP,XC)** constraints
allow exact pairwise bitmask screening. An initial E cutoff is derived from
the original four anchor sizes {16,32,64,128} and refined against the
fine-grid minimum. The search retains the best few X choices for each
Cycle geometry and the best geometry for each X triple, avoiding a giant
materialized six-dimensional candidate array.

The first-Cycle E screen evaluates **every** six-dimensional combination
within the 17-choice X grid that passes the E1/E2/E3 bitmask filter.
Before calculating the anchor E minimum, it now **rejects geometries that
cannot fit the GPU peak-memory budget**. With two-Bank weight streaming,
it evaluates Bank0/Bank1 peaks across the legal later-Cycle width range:
for the GPU-memory-only existence test, a one-layer GPU Region in each
future Cycle minimizes unavoidable GPU weights and GPU KV. If *no* legal
width sequence can fit that GPU-only minimum plus the optional XG slot
scratch, the entire first-Cycle seed is removed **before E ranking**.
The budget matches the final guard: **90% of measured free GPU memory**.
This proves GPU feasibility of at least one possible completion, but not
full CPU/Phone feasibility or fast end-to-end runtime.

There is no per-geometry Top-3 cutoff. The initial anchor-derived
E limit is a conservative screening bound **over GPU-viable candidates**;
actual seed eligibility is checked against the exact per-Cycle-count
`E_min + margin` after the scan. Streaming summaries retain the best
combinations by geometry, by X triple, and by global E so that millions of
screened combinations do not need to be materialized.

Up to **100 diverse first-Cycle seeds in total, shared across the 2/3/4
Cycle counts**, enter the prefix compensation beam (width **8**).
Selection retains a best seed for each feasible Cycle count, then diverse
geometries, diverse X triples and the remaining lowest-E seeds.
Each seed fixes **XC/XG/XP for every subsequent Cycle**.
Later Cycles adjust only G/C/P; a Phone stage can have any positive number
of layers subject to topology, profiled-cost and memory-feasibility checks,
rather than an arbitrary 8-layer limit. On each subsequent Cycle, the Planner recomputes the **maximum GPU Region
weight for each physical Bank** (even-Cycle and odd-Cycle GPU regions),
adds GPU KV, and prunes memory-impossible Beam expansions. Once the last
Cycle has been appended, the original full CPU/Phone/GPU memory feasibility
check runs **before** E-ranked Beam truncation, so low-E but impossible
layouts cannot occupy all eight Beam slots.

The original cumulative prefix E, history and Cycle-width soft-penalty
ranking remains in use. No Chunk re-search occurs after selecting the
first-Cycle seed. Final choices still come from the complete Prompt event
simulation and optional Tensor boundary comparison.

### Complete-layout multi-start and local refinement (profile-only)

The existing Uniform full-layout enumeration also retains **up to two
low-absolute-work candidates per Cycle count (2/3/4)** outside the E window,
after the same memory and Profile checks. The cheap `coarse_ms` service-demand
proxy identifies these six additional data-only DAG candidates. This is
important when E prefers balanced but absolutely slower stations.

After the Uniform, throughput-guided and first-Cycle E/prefix paths have produced
**complete, DAG-simulated** candidates, APPLY_WIDE takes the best contenders
from all three paths for a small **two-round neighborhood refinement**:

- Move one or two layers across any adjacent Region boundary (including the
  Phone-to-GPU boundary between Cycles).
- Move one or two layers between GPU and Phone *within* a Cycle while keeping
  that Cycle's CPU depth fixed, or compensate the shift across two Cycles.
- Try the immediately adjacent grid value for XC, XG, or XP independently.

Every proposed complete layout passes the same two-Bank GPU peak VRAM and
full CPU/Phone/GPU memory checks first. The cached Profile is then used for a
cheap **absolute resource-demand proxy** (not E-min), and each diverse starting
point gets a chance in the shortlist. At most **24 candidates per round** enter
the existing full-Prompt **data-only event simulator** (at most **48 additional**
DAG evaluations), plus at most six global throughput anchor simulations.
There is **no additional real-model inference, RPC benchmark
or Profile collection**. Local improvements are accepted only when their
simulated wall time beats existing candidates; Uniform/Prefix remain available.

`metrics.jsonl` reports `source=uniform`, `prefix`, `throughput`,
`local_uniform`, `local_prefix`, or `local_throughput` according to the
winning candidate (or `tensor` if later boundary refinement wins). It also
includes `throughput_shortlisted`, `throughput_simulated`,
`local_refined`, `local_from_prefix`, `local_from_throughput`,
`local_anchors`, `local_generated`, `local_memory_rejected`,
`local_profile_rejected`, `local_shortlisted`, `local_simulated`, and
`local_improved`. The same counters appear in the single
`REGION_RING_PLAN_SEARCH` log line. `planner-first-cycle-top100.csv` is
unchanged: it still describes the original Prefix first-Cycle seeds, not
the subsequent local search.

The original four-point uniform repeated-Cycle search stays as a separate
A/B control, including its historical 2..8 Phone-length sweep.
The unrestricted Phone search applies to the new first-Cycle prefix path.

Forced XC/XG/XP experiments accept the fine grid above; always specify
all three values together with a complete --force-layout.

### First-Cycle selected-seed diagnostics

With `--planner apply-wide`, each prompt directory now includes
`planner-first-cycle-top100.csv`. This is written **once after planning**,
before model execution, alongside `metrics.jsonl`; no per-task logging or
terminal output is added. The existing planner JSONL record also contains
`first_cycle_seed_csv` when the file was successfully written.

The CSV records **each of the at most 100 selected first-Cycle seeds**
(2/3/4 Cycle counts share the cap), in actual selection order:

- `rank`, `selected_by`: why it survived the global seed cap
  (`CYCLE_BEST_E`, `GEOMETRY_DIVERSITY`, `CHUNK_DIVERSITY`, `LOW_E_FILL`).
- `cycles,first_G,first_C,first_P,first_cycle_layers,XC,XG,XP,first_E`:
  exact initial geometry, independent Chunk choices, and E score.
- `W_*_mspt`, `T_*_mspt`: first-Cycle profiled station and handoff costs.
- `gpu_bank0_min_mib`, `gpu_bank1_min_mib`,
  `gpu_kv_min_mib`, `gpu_peak_min_mib`:
  optimistic first-Cycle GPU VRAM lower bounds (first CUDA Region, at
  least one mandatory second-Cycle GPU layer, and minimum future KV).
- `gpu_full_possible_min_mib`, `gpu_budget_mib`: the tightest full-Cycle
  **GPU-only** requirement attainable over legally sized later Cycles
  when their GPU Regions have one layer each, and the measured allowed
  GPU VRAM. The 100 seeds are selected only after this feasibility check.
  These are still not the actual sizes of a high-E/larger-G completion.
- `prefix_gpu_pruned`, `prefix_full_memory_pruned`: continuations
  eliminated *before* the Beam is limited to eight. The first covers GPU
  Bank/KV memory on every Cycle; the second covers full memory on the
  terminal Cycle, including PC and Phone.
- `prefix_completed`, `duplicates`, `memory_rejected`,
  `profile_rejected`, `dag_rejected`, `simulated`: how many complete
  continuations reached each outcome, with all counts scoped to that seed.
- `best_prefix_layout`, `best_prefix_predicted_ms`,
  `best_prefix_final_E`, `best_prefix_E`: the best fully simulated
  continuation **before** optional Tensor-boundary refinement. These are
  blank if the seed had no successfully simulated continuation.
- `best_gpu_bank0_peak_mib`, `best_gpu_bank1_peak_mib`,
  `best_gpu_kv_mib`, `best_gpu_total_mib`: **actual full-layout** peak
  GPU Bank requirements for this seed's best simulated continuation.
  Unlike first-Cycle lower bounds, these include every selected Cycle.
  Blank when no successful continuation or no VRAM budget was measured.

The Planner JSONL record also reports `gpu_first_pairs_pruned`,
`gpu_first_shapes_pruned`, `prefix_gpu_pruned`,
`prefix_full_memory_pruned`, and `gpu_memory_budget_mib`. The old
`memory_rejected` column is now only for full plans that unexpectedly
fail a final repeat memory check; most memory exclusions happen earlier.
`prefix_completed` may be **less than 8 × first_cycle_seeds** because
memory-infeasible continuations no longer occupy the Beam.

The CSV rows are *not* the 100 best full-Prompt layouts: they are the 100
first-Cycle seeds chosen before prefix compensation. Compare
`best_prefix_predicted_ms` with the Planner JSONL `predicted_ms` to
understand why a uniform base plan or Tensor-boundary refinement won.

### Phone-native graph timing in synthetic Profile

A Phone RPC Server now retains the last three complete, device-synchronized
`ggml_backend_graph_compute()` timings for each graph UID. After the usual
1 warmup and 3 measured runs, PC makes **one additional read-only query**.
That query is outside the Phone-measured interval. The native timestamp spans
one **entire n-layer graph** on Phone, without per-layer PC interaction. It
includes Phone graph execution + local GPU sync; it excludes graph
deserialization, RPC transport and separate SET_TENSOR input uploads.

For Dense Qwen3, the native figure is stored independently as
`phone_server_ms` alongside the existing PC `wall_ms` and
`compute_est_ms` for 5-layer block probes at multiple token sizes,
plus 1-layer and 5-layer Dense wire-size probes. The Planner **still uses**
its existing PC-derived cost, not the new diagnostic value.

The startup `metrics.jsonl` contains `type=phone_native_profile` rows
with `kind`, `layers`, `tokens`, `phone_server_ms`,
`pc_wall_ms`, and `pc_compute_est_ms`. A zero
`phone_server_ms` means *unavailable*, not zero compute.
RPC protocol patch increased from 18 to 19. **Both the PC and Phone RPC
server must be rebuilt from this same commit** or HELLO rejects the pair.

```powershell
Get-Content "$dir\metrics.jsonl" |
    ConvertFrom-Json |
    Where-Object { $_.type -eq "phone_native_profile" } |
    Format-Table kind,tokens,layers,phone_server_ms,pc_wall_ms,pc_compute_est_ms -AutoSize
```

### Experimental Phone Full in-graph residual ADD

For Full (non-directional) Phone blocks, the Meta backend can append the
same in-place final residual ADD used by its legacy Phone->PC output bridge
as the **last node of the already fused Phone main Graph**.

This is **opt-in until numerical parity is checked on the target models**:

```powershell
$env:GGML_META_PHONE_FULL_ADD_FUSION = "1" # fused test
# or
$env:GGML_META_PHONE_FULL_ADD_FUSION = "0" # original baseline
```

Eligibility is decided by structural checks, not a fixed layer number:
Phone-only block; final Phone-owned F32 output; a matching Phone residual
`ffn_inp-L`; the expected PC `l_out-L` destination; identical shapes;
no downstream Phone compute; enough Graph capacity; and no terminal
`l_out` bridge which already completed the residual. Unsupported chunks
**retain the original standalone ADD and output handoff**. Tensor
C2P/P2C and the separate MoE P5 fusion path are not modified.

A common Full Region is already **one Phone-only Meta subgraph**,
typically about 34 Graph nodes for P1 or 69 for P2. The first version
of this experiment accidentally required `phone_block_fused`, which is
only set when *multiple* Meta subgraphs are concatenated. As a result
the normal already-whole-Graph P1/P2 path never entered the experimental
fusion.

This version includes single-SG Phone Full Regions. It copies the existing
Phone graph into the reusable fused-graph arena before appending the ADD;
the cached original graph remains unchanged across Chunks. The final
residual, Phone output buffer alias and PC destination must still pass
the original safety guards. Other layouts continue on the baseline
ADD path.

The sweep writes `phone_full_add_fusion_requested` to each
`prompt_*/config.json`. Check this value to confirm the opt-in flag
was actually inherited. An unset flag is equivalent to `0`.

The fused RPC Graph has its own UID, ensuring an old unfused cached graph
cannot be mistaken for the new node sequence. There are **zero extra
network commands**: PC still prepares and sends the initial input/Graph,
but after that Phone executes its full n-layer Graph **and residual ADD**
in one Graph before PC fetches the completed output. This removes one
ADD Graph command and its intermediate Phone Fence per eligible Chunk;
the final output-ready Fence and PC-directed GET are still needed.

To verify a proposed optimization, run **the same prompt, layout,
tokenization, seed and device build** once each with the flag 0 and 1.
Give the resulting JSONL files to:

```powershell
python .\tools\region-ring-experiments\check_phone_full_add_fusion.py `
    "path\to\baseline\metrics.jsonl" `
    "path\to\fused\metrics.jsonl"
```

The check enforces equal layout/Chunk identity and unchanged GET count
and bytes. It displays `graph_single_add_count` reductions and elapsed
wall differences. **It is a communication/graph-structure check, not
numerical parity**: a sweep `PASS` confirms the process finished, NOT
that its logits match baseline. Compare output tensors/logits or run the existing
numeric parity suite separately before enabling this in the default
Planner. A final Phone Region may have extra output graphs; it is never
force-merged by this optimization.

For detailed fallback reasons only (not in timed experiments), enable
`GGML_META_PIPELINE_DEBUG=1` and filter `[PHONE_FULL_ADD_FUSION]`.

### Phone Full graph shape vs boundary residual ADD

Each successful Phone RPC Graph Compute/Recompute (including snapshot
variants) is classified from its actual client-side `ggml_cgraph`:
`graph_multi_count` and `graph_multi_nodes` (graphs with more than
one node, and their summed node counts), `graph_single_add_count`
(exactly one ADD node), and `graph_single_other_count`.
Per-Region JSONL and the sweep CSV contain these four new counters.
The categories should sum to the existing Graph command counts.
No changes to the execution graph, Phone server protocol, or timing critical
path are made by this diagnostic.

For example, 6 multi-node graphs plus 6 single-node ADDs in a 6-Chunk
Phone Region would explain the observed 12 Graph commands without implying
the Transformer was split into 12 Phone graph executions. Check layer
coverage before claiming that the multi-node graph spans all n layers.
ADD fusion is **not enabled** until correctness and boundary ownership
are validated for variable P1/P2/Pn Dense layouts.

### Phone Full Region RPC command counters (experiment only)

When `LLAMA_REGION_RING_METRICS_FILE` is set and a threaded, overlapping,
**all-Full G/C/P** layout is used, the Phone worker reads the existing RPC
client statistics immediately before and after each Phone Full Chunk. Counters
are summed by Region and written **only after the UBatch finishes**. The
`region_ring` JSONL record includes `phone_rpc_available` and
`phone_rpc_regions`, with `region`, `layer_begin` (inclusive),
`layer_end` (exclusive), `chunks`, `set_tensor_count`,
`set_tensor_bytes`, `graph_compute_count`,
`graph_recompute_count`, `graph_snapshot_count`,
`get_tensor_count`, and `get_tensor_bytes`.

The `summary.csv` adds a `phone_rpc_regions_json` column preserving
UBatch/Region identity and flattened `phone_rpc_*` totals.
`set_tensor_*` counts successful **ordinary RPC_CMD_SET_TENSOR**
commands and their *tensor data payload*, excluding command framing,
hash-elided writes and fused snapshot commands.
`graph_snapshot_count` covers the two snapshot-recompute variants;
it is separate from plain `GRAPH_RECOMPUTE`.
`get_tensor_*` covers ordinary `GET_TENSOR` (including staged GET),
not READY/PARTIAL mailbox or Snapshot returns. Staged GET has no split
header/payload phase timing, only the existing total counter.

This is a **client-only** measurement: the Phone server protocol does not
change. No per-Chunk terminal output, no new RPC messages, no changed
Planner/Graph/Bank scheduling. Directional Tensor layouts are intentionally
excluded because their independent return workers can overlap and make
per-Region RPC snapshot attribution ambiguous. Missing statistics are marked
unavailable instead of reporting false zeros.

In PowerShell, after running the usual prompt sweep, inspect:

```powershell
Get-Content "$dir\metrics.jsonl" |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object { $_.type -eq "region_ring" -and $_.tokens -eq 358 } |
    ForEach-Object { $_.phone_rpc_regions } |
    Format-Table region,layer_begin,layer_end,chunks,set_tensor_count,set_tensor_bytes,graph_compute_count,graph_recompute_count,graph_snapshot_count,get_tensor_count,get_tensor_bytes -AutoSize
```

### Runtime cleanup: Full-only CPU scheduling and Meta graph measurement

For layouts containing only G/C/P Full regions (no C2P/P2C Tensor),
CPU Full chunks now run directly in the Region CPU worker rather than being
submitted to a second Meta CPU executor and immediately waited on. The
existing task dependencies, PREPARE lock, CPU execution gate and output
synchronization are retained. Directional Tensor layouts still use the
original Meta CPU task queue. To restore the old path for A/B tests on
an all-Full layout, set
`LLAMA_HYBRID_REGION_RING_CPU_FULL_META_QUEUE=1`.

The selected mode is saved as `cpu_full_meta_queue`. Successful per-Chunk
GPU Bank-use and weight-cache-preservation diagnostics are now DEBUG,
instead of unconditional ERROR logs; failures and summaries remain.

End-of-UBatch telemetry also saves existing Meta backend counters:
`meta_graph_rebuild_ms`, `meta_graph_execute_ms`,
`meta_graph_other_ms`, `meta_graph_calls`, and
`meta_graph_rebuilds`. These help distinguish Phone graph rebuild costs
from Phone execution, without any new hot-path measurements, RPC requests
or model runs. They overlap with other measured intervals and must not
be added to `ring_wall_ms`.

### Phone multi-graph cache: disabled for Meta view-lifetime safety

The initial Phone cache experiment kept PC GGML Graph/Scheduler instances
for each Phone Region and Chunk shape. With an interleaved Dense Qwen3 run,
the Meta backend failed with `META_MISSING_SIMPLE` for
`cache_k_l11 (view)` / `SET_ROWS` (assertion in ggml-backend-meta.cpp).
This is a **runtime correctness failure**, not a Planner cost error.

Meta's temporary simple-tensor view mappings rotate across three
`stc_compute` generations. Multiple long-lived Scheduler graphs may hold
Tensor references beyond that rotation. The existing Phone RPC UID cache does
not guarantee validity of the PC-side Meta mappings. Simply enlarging the
rotation count is not a complete fix.

The opt-in `LLAMA_HYBRID_REGION_RING_PHONE_GRAPH_CACHE=1` now **fails
closed** and reports `[REGION_RING_PHONE_GRAPH_CACHE] event=FALLBACK
reason=META_DYNAMIC_VIEW_LIFETIME`. Runtime uses the established main
Phone Scheduler; the JSONL/CSV fields `phone_graph_cache=false`,
`phone_graph_slots=0`, `phone_graph_slot_revisits=0` reflect that.
`phone_graph_reuses` still counts original GGML graph reuse.

RPC client/server code is restored to the pre-experiment baseline.
To retry multi-graph caching, Meta first needs per-graph pinning/ownership
of dynamic Tensor View mappings, lifetime-safe invalidation and tests of
interleaved Region, varying Chunk and KV writes. No extra Planner simulations
or inference runs are introduced by this guard.

### Single Phone Graph: ready-only Region affinity (opt-in, low risk)

Set `LLAMA_HYBRID_REGION_RING_PHONE_GRAPH_AFFINITY=1` to test one fixed
Phone Region with an **unchanged** PC GGML Scheduler/Graph. The selected target
is the first nonfinal full Phone Region (usually Region index 2), at its
regular `XP` token shape. After successfully running that shape, if another
Chunk of the **same Region and actual token count** is already READY, the Phone
worker prefers it over earlier-enqueued Phone tasks. If not ready, the
scheduler immediately falls back to normal FIFO, without blocking.
The exact per-Region causal/KV dependencies are still verified by the
existing READY scheduler, and the option is disabled for directional Tensor.

The existing `llm_graph_result::can_reuse()` remains the correctness gate:
if the KV mask dimensions, output mode, or other graph params change, the
normal `model.build_graph()` path runs. Compatible Graphs use existing
`set_inputs()` to update Chunk hidden states, positions, KV indices and
attention masks; the RPC backend can use `GRAPH_RECOMPUTE` after a stable
graph UID has been registered. No additional Scheduler, Meta dynamic
Tensor-view pinning, Phone-side model graph builder, or persistent cache
allocation is introduced. This is **not** initialization-time pre-registration
and is independent of the unsafe `PHONE_GRAPH_CACHE=1` guard above.

Each end-of-UBatch JSONL/CSV now reports `phone_graph_affinity`,
`phone_graph_affinity_region`, `phone_graph_affinity_tokens`,
`phone_target_graph_tasks`, `phone_target_consecutive`,
`phone_target_graph_reuses`, and `phone_target_consecutive_reuses`.
Compare the same forced layout, on/off, for actual graph reuse,
`phone_prepare_ms`, `meta_graph_rebuild_ms`, `wall_ms`, and correctness.
A consecutive READY Chunk does not guarantee topology reuse: the native
Graph check can still reject it. No extra real model evaluations or
per-Chunk telemetry were added.

### GPU Bank peak reservations during model loading

Streaming GPU ranks alternate physical Bank A/B. A Region layout with
G10/G10/G11 needs Bank A to grow when rank2 replaces rank0. Doing this during
prefill while Bank B computes may hit CUDA allocation or synchronization
problems. The loader now builds and allocates later GPU rank graphs in their
respective Banks BEFORE priming G0/G1, without uploading future weights.
Each Scheduler's weight-cache capacity is retained across graph resets.
This moves any necessary peak allocations out of the timed prefill.
The change does NOT prove allocation is the root cause of CUDA failure.

`LLAMA_HYBRID_REGION_RING_GPU_BANK_PEAK_RESERVE=0` disables the new step
(default ON), for an unchanged-path A/B test. The load emits
`[REGION_RING_GPU_BANK_PEAK]` per later rank and
`[REGION_RING_GPU_BANK_PEAK_SUM]` with both cache capacities.
`[REGION_RING_GPU_BANK_CAPACITY] event=RUNTIME_GROW` is emitted only if
a runtime refill still increases the cache size. A CUDA fatal path now
flushes a single `[CUDA_FATAL]` line containing the CUDA error string,
offending CUDA call and function, even with `-lv 1`.

### Phone Graph and Split Prepare phase metrics

The Region Ring records `phone_graph_reuse_check_ms`,
`phone_graph_reset_ms`, `phone_graph_build_ms`,
`phone_graph_alloc_ms`, `phone_input_set_ms`,
`phone_split_prepare_ms` and `phone_graph_reuse_count`
in the per-UBatch JSONL and per-Prompt CSV. These are aggregated from
already-existing preparation timers, with no new execution-time logs.

The Graph phases and Split Prepare are subsets of `phone_prepare_ms`;
Split Prepare overlaps `phone_compute_range_ms`. Do not add their
totals to `phone_backend_wall_ms`. Graph caches, scheduling and GPU
Bank lifetime remain unchanged.

### RPC return-phase split (ordinary GET_TENSOR vs Snapshot)

For a PC process with `LLAMA_REGION_RING_METRICS_FILE` enabled,
ordinary `RPC_CMD_GET_TENSOR` uses the already supported two-step
request/response receive sequence. It now accumulates atomic counters,
without per-Chunk printing, into `phone_result_get_count`,
`phone_result_get_mib`, `phone_result_request_ms`,
`phone_result_response_wait_ms`, `phone_result_payload_recv_ms`,
and `phone_result_rpc_total_ms`. Only transfers observed *inside*
Meta graph execution are included; staged/other RPC paths may be omitted.

**Response/header wait is not pure Phone compute time or TCP time.**
It can include remote execution completion, server queuing and device
read. Payload receive includes socket and local host-memory copy.
Snapshot returns remain separately measured by
`phone_snapshot_return_count`, `phone_snapshot_ready_wait_ms`,
and `phone_snapshot_payload_recv_ms`. Do not sum these overlapping
metrics with `meta_phone_to_pc_copy_ms` or `phone_backend_wall_ms`.

No server RPC protocol or Phone execution behavior is changed. Outside
the opt-in experiment the original `send_rpc_cmd()` path is unchanged.
Both return paths are summarized once per UBatch; prior CSVs without
these columns produce `None`, not invented zero measurements.

## Results

Each Prompt's completed report now saves the full-Prompt **DAG-predicted
makespan in milliseconds**, alongside the official measured Prefill result,
in both `result.json` and the run's `summary.csv`:

- `selected_dag_sim_ms`: predicted DAG wall time of the Planner's best
  candidate (the existing `predicted_ms` value).
- `final_dag_sim_ms`: predicted DAG wall time for the layout actually chosen
  for execution; uses `selected_dag_sim_ms` when `plan_applied=true`,
  otherwise `baseline_predicted_ms` when `plan_applied=false`.
- `final_dag_source`: `selected` or `baseline`, to make fallback visible.
- `dag_plan_tokens`: token count the Planner simulated; this is a planning
  input and can differ from `actual_prefill_tokens`.

A missing or rejected Planner record leaves the new prediction fields blank;
it never substitutes the measured Region Ring time as a DAG estimate. The
terminal also prints `final_dag_sim_ms` on the existing one-line
per-Prompt summary. These values are **estimated full-Prompt completion
times**, not how long the simulator software took to execute, and not measured
inference times. `prefill_ms` remains the official real measurement.
No additional DAG runs, Profile probes, RPC traffic, or hot-path logging are
introduced.

```text
experiment-results/
  YYYYMMDD-HHMMSS-PID/
    summary.csv
    prompt_64/
      config.json
      planner-first-cycle-top100.csv
      metrics.jsonl
      engine.stderr.log
      output.stdout.txt
      result.json
    prompt_128/
      ...
```

The experiment data logger is opt-in via
`LLAMA_REGION_RING_METRICS_FILE=<path-to-jsonl>`; it appends:

- `type=planner`: exact proposed and baseline layouts; E, predicted time,
  selected Chunk sizes and whether the plan was actually applied.
- `type=region_ring`: **one in-memory record per complete ubatch** after workers join;
  accumulated CPU/CUDA/Phone compute-range, graph preparation,
  output readback/synchronization, ready/gate waits, overlapped execution,
  GPU Bank refill, H2D and GPU Bank blocking. Records are flushed when the
  formal `llama_perf_context_print` call occurs. Warmup records are discarded
  by the official performance reset.
- `type=measurement_start`: emitted after warmup at the official timing
  reset; the CSV excludes pre-reset/warmup Region Ring ubatches.
- `type=perf`: native `llama_perf_context` load/prefill/decode time and
  **actual** token counts, written by `llama_perf_context_print`.
- Meta copy profile: one snapshot at the start and one after all workers join.
  `meta_pc_to_phone_copy_ms`, `meta_phone_to_pc_copy_ms`,
  `meta_phone_backend_ms` and `meta_phone_rpc_ms` are measured
  **cumulative Meta service/copy times**, and may overlap. They do not
  measure pure TCP socket transfer time or bytes for every boundary.

`-lv 1` suppresses informational/verbose diagnostics, while fatal/error
messages are saved to `engine.stderr.log`. No raw CLI content or detailed
per-Chunk traces appear in the terminal.

## Fixed layout without startup profiling

For a repeatable PC/Phone runtime trace, use `-SkipProfile` together with
`-Planner apply-wide`, `-ForceLayout`, and all three `-ForceXC/-ForceXG/-ForceXP`
arguments. This skips the model-load Hybrid synthetic compute/network profile
and automatic Planner search; it does **not** disable runtime timing,
Phone autonomous Graph registration, or the mandatory GPU Bank preload.
The model adopts the explicit layout before weights are placed. Missing or
invalid forced parameters abort instead of falling back to an implicit plan.

~~~powershell
.\tools\region-ring-experiments\run_prompt_sweep.ps1 `
  -Model "E:\llama\models\Qwen3-14B-Q4_K_M.gguf" `
  -Rpc "10.39.52.114:50052" `
  -PromptDir ".\single-prompt-512" `
  -Out ".\planner-test-results-512-trace" `
  -Planner apply-wide -SkipProfile `
  -ForceLayout "G9,P1,G9,P1,G9,P1,G9,P1" `
  -ForceXC 64 -ForceXG 128 -ForceXP 128
~~~

The sweep reports `skip_profile=True` and the actual runtime layout.
DAG predicted time is intentionally empty in this mode (no Planner search
has run). Rebuild the PC executable after updating C++, otherwise the
new script flag cannot bypass profiling in the older binary.

## Timing interpretation

- **Official prefill throughput** is `actual_prefill_tokens * 1000 / prefill_ms`.
- `ring_wall_ms` sums individual Region Ring ubatch wall times. It is a
  diagnostic, **not** the official prompt evaluation time.
- CPU, CUDA and Phone `compute_range_ms` include backend submit/wait/sync
  and are **not pure device-kernel times**.
- `output_sync_ms` includes output readback and synchronization; it is
  **not** equivalent to pure socket/network transfer time.
- `meta_pc_to_phone_copy_ms` and `meta_phone_to_pc_copy_ms` are observed
  Meta copies (including any underlying RPC work). They are **not** socket-only
  times, and must not be added to total device service without overlap handling.
- Per-device busy intervals, Prepare, H2D, output sync and waits overlap.
  **Never add them up to obtain prefill wall time.**
- GPU Bank A/B preload is included in model/load time, but not in Prefill.
  Rolling replacement H2D and GPU Bank wait appear separately.
- `estimated_{gpu_to_cpu,cpu_to_gpu,pc_to_phone,phone_to_pc}_activation_mib`
  are **modeled** FP32 hidden-state handoff payloads derived from the actual
  full G/C/P layout and measured ubatch token count. They are not observed
  socket bytes and exclude all extra graph/control traffic. They are blank
  for layouts containing Directional C2P/P2C Tensor boundaries.
- Pure PC-to-Phone socket transmit/receive and Phone GPU device execution
  require a separate detailed RPC-side diagnostic run. This lightweight
  benchmark intentionally does **not** enable per-Chunk Meta tracing.

The sweep launches exactly one inference process for each matching prompt.
For a fixed-plan length study, keep the same layout across inputs using
manual `--force-layout`; for an auto-plan study, let `apply-wide` replan
per input. Keep these two experiment types separate in the final report.

## Experiment validity checks

The runner marks a row `PASS` only when the subprocess exits normally,
official `type=perf` data is present, and the measured Region Ring records
are complete and successful. `NO_PERF`, `NO_RING`, `NO_METRICS`, and
`INCOMPLETE_RING` are distinct failure statuses; inspect the per-prompt
`engine.stderr.log` for details. All subprocess stdout/stderr are redirected
to files, so the terminal only shows a short per-prompt completion line.

The screenshot's `prompt_64.txt` through `prompt_512.txt` fit the default
`-b 512 -ub 512` input size. For larger prompts, take care: the official
runner may split prefill across multiple ubatches. Record
`ring_ubatches` and verify GPU Bank reinitialization/correctness for
three-or-more GPU Regions before treating multi-ubatch streaming results as
validated. Increase `-Batch` and `-UBatch` with the PowerShell wrapper
only when your PC/Phone memory budget supports larger graphs.

To run a reproducible fixed-plan study with the PowerShell wrapper:

```powershell
.\tools\region-ring-experiments\run_prompt_sweep.ps1 `
    -Model "E:\llama\models\Qwen3-14B-Q4_K_M.gguf" `
    -Rpc "10.39.52.114:50052" `
    -ForceLayout "G6,C2,P4,G6,C2,P4,G6,C2,P4,G6,C2,P4" `
    -ForceXC 32 -ForceXG 64 -ForceXP 128
```

The fixed example contains 48 layers; substitute a layout whose counts
sum to your actual model depth.


## Phone-autonomous final: offline Planner calibration (2026-11-03)

The autonomous 358-token experiment registers 18 phone graphs *before*
launching the Region Ring workers and returns 18 P2C frames (6 from the
terminal L39) *before* running the PC-only Head. A historical planner that
charges graph registration on the Phone compute lane and omits the terminal
return/head under-predicts the true runtime.

The exact DAG simulator now opts into these semantics only when the
`LLAMA_REGION_RING_PHONE_AUTONOMOUS`,
`LLAMA_REGION_RING_PHONE_STATIC_TEMPLATES`,
`LLAMA_REGION_RING_PHONE_INPUT_STREAM`, and
`LLAMA_HYBRID_REGION_RING_PHONE_RETURN_STREAM` flags are on. With
`LLAMA_REGION_RING_PHONE_AUTONOMOUS_FINAL=1`, the terminal Phone region
sends its six l_out frames and the Head executes after *all* frames drain.
The legacy Meta/GET paths are unchanged.

Offline audit of an existing run (no network, model or inference needed):

```powershell
python .\tools\region-ring-experiments\audit_plan_calibration.py `
  --run "E:\llama\llama-tensor-v2\planner-test-results-full-region-v7\20261103-190834-41376" `
  --case "prompt_358" --rpc-log .\rpc.log
```

The audit prints observed-vs-recorded Planner wall times and CPU/GPU/Phone
service demand when available, and suggests *optional* calibration
overrides. For the single 2026-11-03 autonomous-final 358-token sample,
Graph setup was 432.766 ms for 18 graphs (24.043 ms/graph), PC Head was
184.839 ms, and the Phone P2C Sender emitted 18 frames. The overrides
for a later Planner-only simulation are:

```powershell
$env:LLAMA_REGION_RING_PLAN_PHONE_AUTO_SETUP_PER_GRAPH_MS = "24.043"
$env:LLAMA_REGION_RING_PLAN_PHONE_AUTO_HEAD_MS = "184.839"
```

Do not treat the old `final_dag_sim_ms` as the new calibrated prediction:
a new event DAG pass is required, not a scalar correction. The existing
Phone-to-PC GET curve is *still a proxy* for P2C Stream, and the scoring
still uses conservative shared-link serialization; do not encode one noisy
Wi-Fi run as a permanent throughput multiplier. Validate a few stable
runs before changing transport rankings.

Tests: build/run `test-region-ring-planner` offline; Python audit tests
are `python -m unittest test_audit_plan_calibration.py` from the same
tools directory.


## Real-path Stage Profile for Planner candidate ranking (experimental)

Use actual CPU/GPU Stage Graphs and Phone autonomous Graph registration,
Slot Upload/Prepare and Compute. Only service time is imported. Queue wait
(verified_to_upload_ms, prepare_queue_ms and compute_queue_ms) is diagnostic,
not added to the Profile, because DAG models queuing separately.

### Bounded sampling

The first bootstrap reuses the one-pass fixed-layout runner, so each
probe still executes one complete prefill. This is once per model/hardware
Profile, NEVER per Planner candidate. A completely isolated Stage-only
microbenchmark requires disposable KV state and remains future work.

Rebuild PC and Termux RPC Server at the same commit, and start the Phone
RPC Server with environment GGML_RPC_REAL_STAGE_PROFILE=1. Then run on PC:

~~~powershell
.\tools\region-ring-experiments\run_real_stage_profile.ps1 -Model "E:\llama\models\Qwen3-14B-Q4_K_M.gguf" -Rpc "10.39.52.114:50052" -PromptFile "D:\prima.cpp\prompts\prompt_358.txt" -Grid small
~~~

Grid small does one known-layout, 64-token one-pass probe. Grid medium
does 16 one-pass probes across P1/P3/P5, CPU1/4/8 and Token sizes
16/32/64/128. All runs save their own metrics and logs. The runner sets
and restores the Phone autonomous and task-trace flags.

After copying the Phone RPC log to PC, build a CSV from all probes:

~~~powershell
python .\tools\region-ring-experiments\build_real_stage_profile.py --run ".\real-stage-profile-results" --rpc-log ".\rpc.log" --output ".\real-stage-profile.csv"
$env:LLAMA_REGION_RING_REAL_STAGE_PROFILE_CSV = (Resolve-Path ".\real-stage-profile.csv").Path
~~~

The CSV fields are device, layers, tokens, kv_tokens, setup_ms, upload_ms,
prepare_ms, compute_ms, terminal, samples. CPU/GPU use actual Chunk Trace
service; Phone uses PC build/register and Phone Upload/Prepare/Compute.
Missing shapes use the existing independent Profile instead of invented
zeroes. Never mix Profile samples from a different model or hardware.

### DAG resources

Phone autonomous Graph registration is upfront Setup. Phone Upload/Prepare
runs on a dedicated lane and may overlap the single Phone Compute worker
by one KV-ordered Chunk, with two shared Phone Slots across regions.
Phone P2C Sender frames are serialized; six terminal l_out frames drain
before the PC Head. Uniform, Prefix and Local search budgets and the
single final real inference are unchanged. Network curves are not refitted.

Offline tests: test-region-ring-planner; from tools/region-ring-experiments
run python -m unittest test_build_real_stage_profile.py.


### Phone Graph Preparation / HTP Lock Timeline Trace

The diagnostic-only timeline trace is enabled on the Phone with:

    GGML_RPC_PHONE_GRAPH_PREP_TRACE=1

The trace uses the Phone monotonic clock only. Never subtract timestamps from
the PC clock or merge separate Phone runs. The legacy per-Chunk HTP path and
the Region-prepared HTP path now emit the same PHONE_GRAPH_PREP_TRACE record
format. No scheduler, lock, graph, scratch, or execution policy is changed by
enabling the trace.

Important events:

- PREP / LEGACY_CONTEXT_CREATE, LEGACY_GRAPH_MIRROR,
  LEGACY_TEMP_BUFFER_ALLOC, LEGACY_INPUT_COPY, LEGACY_OP_CHECK:
  traditional per-Chunk HTP graph preparation stages.
- PREP / CPU_BUILD_SIDE, KV_ALLOC_BIND, ARENA_ALLOC_MAP, ARENA_REUSE,
  TENSOR_BIND, NODE_LOWER_REGISTER, GRAPH_PUBLISH:
  Region-prepared graph stages.
- PREP / GRAPH_PREP_NEED: a prepared Region/Layer begins requesting its HTP
  Session for device-side preparation.
- PREP / GRAPH_READY: the corresponding graph is ready for execution.
- COMPUTE / GRAPH_NEED: the compute worker has a Chunk whose graph is needed.
- COMPUTE / SESSION_LOCK_ACQUIRED and LOCK_WAIT / LOCK_HOLD:
  per-Session lock acquisition and ownership intervals.
- COMPUTE / NPU_COMPUTE_SYNC: synchronized HTP execution interval.

GRAPH_READY has path-specific semantics: for the traditional path it means
the HTP mirror, allocations, input copies and op checks are complete; for the
Region-prepared path it means the fixed graph has been compiled and published.
Compare each path's readiness against its own GRAPH_NEED event. A graph that
was prepared early may have a long ready-to-need lead time; this is not stall.

Generate a timeline PNG and event CSV on a machine with Python and matplotlib:

    python tools/region-ring-experiments/plot_graph_prep_timeline.py phone.log --out out/graph-prep

Optional: select one RUN id with --run RUN_ID. Add --include-lock-hold to draw
lock ownership intervals; by default the chart emphasizes waits and work spans.
The script writes graph-prep_events.csv and graph-prep_timeline.png.

For the A/B experiment, keep the same model, prompt, placement, chunk shape,
build, and Phone configuration. Use the legacy HTP path for the traditional
baseline and the Region-prepared HTP path for the candidate. Run a separate
lock-granularity control with GGML_RPC_PHONE_NPU_SESSION_LOCKS=0. Do not change
more than one factor in a comparison.


## Experimental serial Phone GPU / Hexagon NPU Layer assignment

The opt-in serial Phone HTP path lives on
`feat/region-ring-phone-npu-layer-serial-20261104`.
It preserves the **existing PC visible topology** (CPU + RPC0 / Phone
GPUOpenCL), the `G/C/P` Layer parser, PC PUSH and P2C stream. A selected
**whole Phone Region** executes on a privately initialized HTP0 backend
instead of the OpenCL backend. All Phone GPU/HTP graphs share **one compute
worker**, and cannot compute concurrently. This is Layer/Region ownership,
**not** tensor parallelism or individual Attention/FFN splitting.

The old NPU `Q4_K` / `Q6_K` support was restored from
`feat/phone-gpu-npu-20261012`. Both the Android OpenCL and Hexagon
backends need to be built and registered on the Phone. The HTP repack
buffer must be enabled (`GGML_HEXAGON_HOSTBUF=1`, the default).

### Phone RPC configuration

Set this **on the Phone, before launching RPC Server**:

```sh
# Alternate complete Phone layers: P region 1 and 5 on GPU,
# P region 3 and 7 on HTP. Indices are 0-based Region IDs.
export GGML_RPC_PHONE_NPU_SERIAL_REGIONS=3,7
export GGML_RPC_REAL_STAGE_PROFILE=1

# Use the Phone RPC Server already built with OpenCL + HTP support.
./ggml-rpc-server --device GPUOpenCL -H 0.0.0.0 -p 50052
```

For the exact 40-layer `G9,P1,G9,P1,G9,P1,G9,P1` layout:

| Region ID | Full Layer | Phone execution backend |
| --- | --- | --- |
| 1 | L9 | Adreno / OpenCL |
| 3 | L19 | Hexagon / HTP0 |
| 5 | L29 | Adreno / OpenCL |
| 7 | L39 | Hexagon / HTP0 |

Setting `GGML_RPC_PHONE_NPU_SERIAL_REGIONS=1,3,5,7` routes all four
Phone Layers to HTP; leaving it **unset** keeps the existing GPU-only
behavior. Invalid region indices, missing HTP0, a non-OpenCL visible RPC
device, multi-layer NPU Region or inconsistent Layer binding fail closed.

### PC fixed-layout run

The PC uses the same benchmark commands as GPU-only; **do not** expose
HTP0 as a second RPC device on the PC. Use `-SkipProfile` so fixed
Layout testing does not rerun the Planner's synthetic Profile:

```powershell
.\tools\region-ring-experiments\run_prompt_sweep.ps1 `
  -Model "E:\llama\models\Qwen3-14B-Q4_K_M.gguf" `
  -Rpc "10.39.52.114:50052" `
  -PromptDir ".\single-prompt-512" `
  -Out ".\planner-test-results-512-npu-serial" `
  -Planner apply-wide -SkipProfile -Streaming on `
  -NPredict 32 -Threads 8 -Batch 512 -UBatch 512 `
  -ForceLayout "G9,P1,G9,P1,G9,P1,G9,P1" `
  -ForceXC 64 -ForceXG 128 -ForceXP 128 `
  -LogVerbosity 2
```

Phone-side evidence required before calling it an NPU run:
`[PHONE_NPU_SERIAL] event=BACKEND_INIT`, one `REGISTER` for
every selected Chunk, and `EXECUTE ... backend=HTP0 status=PASS`.
The Phone serial NPU executor explicitly fences OpenCL input writes,
copies dynamic inputs to HTP, runs one full-Layer graph, and copies the
terminal `l_out` back into its original OpenCL output buffer before the
unchanged P2C capture. At input-stream teardown it copies HTP KV back
to the canonical OpenCL cache for the existing Decode path; verify
`[PHONE_NPU_SERIAL] event=KV_SYNC ... status=PASS`. An HTP unsupported
op or allocation error is a **FAIL**, not a silent GPU fallback.

### First validation: correctness before throughput

1. Run GPU-only with the same fixed Layout, prompt and seed; keep the
   generated output, Prefill and Decode timing as baseline.
2. Restart Phone Server with `GGML_RPC_PHONE_NPU_SERIAL_REGIONS=7` to
   test one complete terminal Layer on HTP. Inspect registration,
   `EXECUTE`, `KV_SYNC`, and numeric/output parity. Do not assume
   a PASS status implies logits parity.
3. Try `3,7` only if one-layer HTP correctness passes. Compare
   Prefill, Phone `stage_ms / compute_ms / return_ms`, and Decode.
4. Run a multi-Chunk / multi-UBatch context and compare final logits,
   especially the first Decode token after KV synchronization.

For an automated **routing/KV** check after recording the Phone RPC log:

```powershell
python .\tools\region-ring-experiments\check_phone_npu_serial.py `
  --phone-log .\phone-rpc-512.log `
  --regions 3,7 --chunks 4
```

For a single-Layer first run, use `--regions 7` and set the
Phone environment variable to `7`. This checker cannot prove logits
parity; compare model outputs and per-layer tensors separately.
The checker has an offline test:

```powershell
python .\tools\region-ring-experiments\test_check_phone_npu_serial.py
```

This is experimental and has **not** been compiled or tested on the
Snapdragon/HTP device in this patch. The initial implementation
intentionally copies full Layer weights and KV into private HTP
allocations, so first-use HTP preparation may be slower than GPU-only.
Do not report a speedup until full-graph support, KV parity, and
end-to-end Prefill are measured. A stand-alone host policy test is at
`tools/region-ring-experiments/test_phone_npu_serial_policy.cpp`.

