# Phone graph preparation / compute interference trace

This experimental branch extends the graph-preparation trace branch
(`67f407d`). Region-wide locking remains the default. Opt-in layer-scoped
locking is restricted to the HTP-only, graphless, direct-host chain and
requires per-session locking. It does not change the Planner, wire protocol,
Scratch ownership, fixed graph UIDs, KV layout or compute-worker count.

## Run

Rebuild and install the existing Android phone package (both the RPC and
Hexagon libraries have changed). Keep the validated Full Cycle PC command,
layout, profile, HTP session count and phone environment. Enable only:

```sh
export GGML_RPC_PHONE_GRAPH_PREP_TRACE=1
export GGML_RPC_PHONE_CHUNK_TIMELINE=1
```

Startup must show both `[PHONE_GRAPH_TRACE_CONFIG] component=RPC version=3` and
`component=HEXAGON version=3`, with `enabled=1`. Do not start an expensive
inference run until both appear in the newly opened log. Trace spans use
stderr directly. In this diagnostic branch, when the dedicated graph flag
is unset, graph tracing inherits `GGML_RPC_PHONE_CHUNK_TIMELINE`; explicit
`GGML_RPC_PHONE_GRAPH_PREP_TRACE=0` still disables graph spans.

Capture the complete phone server stdout/stderr into a new log; run one
longest prompt (Qwen3-32B, prompt_1024_10, 1855 tokens) with the same Full
Cycle options as the archived 2026-11-27 experiment. Copy the phone log
to the host. Do not concatenate logs from different phone processes.

```sh
python tools/region-ring-experiments/plot_phone_graph_preparation.py --self-test
python tools/region-ring-experiments/plot_phone_graph_preparation.py phone.log --out graph-prep-trace
```

If multiple runs are present, the analyzer defaults to the latest run with
compute records; use `--run <id>` to select another. Use
`--start-ms` and `--end-ms` to zoom the SVG. These offsets are relative
to the earliest traced span of the selected run.

## Outputs

- timeline.svg: per-backend preparation, memory, lock and compute tracks.
- spans.csv: observed spans; layer/chunk -1 means not applicable.
- phase-summary.csv: counts, summed durations, union durations, recorded bytes.
- lock-summary.csv: per-mutex waits, holds, observed contention intersections.
- summary.json: union of waits and contention across lock keys.

## Interpretation

* `compute_wait_overlapping_prep_hold_union_ms` measures selected compute
  jobs' observed lock waits intersected with preparation holds on the
  same mutex. `prep_wait_overlapping_compute_hold_union_ms` measures the
  converse. Neither is an exact counterfactual end-to-end saving.
* `GLOBAL` denotes the global mutex fallback, not a physical HTP device.
  `NPU_COMPUTE_SYNC` is the host graph-compute call and synchronization
  interval, not a hardware-only kernel timestamp.
* In REGION mode a compute task can hold multiple session mutexes throughout
  the chain and publication. In LAYER mode each host-synchronized layer
  holds exactly its own Session lock. The separate shared run-lifetime guard
  permits concurrent graph preparation but prevents RUN teardown, Plan
  reset/early-weight mapping and independent calibration during execution.
  The lifetime guard is not a device lock. Final release timestamps are sampled just after the
  original lock collection is destroyed; small timing discrepancies are
  possible. Per-session durations must not be summed as wall time.
* Physical allocation API events lack run/layer tags. They include all
  backend allocations and are shown within the selected run's time window.
  mmap API wall time is not necessarily the entire device-side mapping cost.
  Nested phase durations are not additive; recorded byte counts include
  capacities, logical sizes and actual allocation sizes depending on phase.
* The trace does not yet measure all input-ready-but-unregistered graph
  waiting or every other session-lock caller. Use the existing chunk
  timeline to inspect registration and input events; do not attribute all
  uncovered lock waits or gaps to graph preparation.
* Logging itself can perturb timing. Compare throughput with the trace
  disabled, and run performance ablations without tracing. The layer-lock
  implementation has not been validated on Android yet; no correctness or
  speed improvement is claimed until that validation.

## Suggested A/B: Region vs Layer locking

Use the same Android build in both arms. Preserve the validated phone
startup command, library search paths, model, environment and 4 HTP
sessions. The real local-mode variables have the QWEN3 prefix
(`GGML_RPC_PHONE_QWEN3_LOCAL_ONLY`, `_LOCAL_GRAPHLESS`,
`_LOCAL_DIRECT_INPUT`, `_LOCAL_DIRECT_P2C`, `_LOCAL_HTP_PRECOMPILE`).

```sh
export GGML_HEXAGON_NDEV=4
export GGML_RPC_PHONE_HTP_ONLY=1
export GGML_RPC_PHONE_NPU_SESSION_LOCKS=1
export GGML_RPC_PHONE_NPU_SESSION_SCRATCH=1
export GGML_RPC_PHONE_QWEN3_SHARED_SCRATCH=1
export GGML_RPC_PHONE_GRAPH_PREP_TRACE=1
export GGML_RPC_PHONE_CHUNK_TIMELINE=1

# B: scratch reuse, original region-wide locking (default)
export GGML_RPC_PHONE_NPU_LAYER_LOCKS=0
# D: scratch reuse, layer-scoped locking (change for second fresh process)
# export GGML_RPC_PHONE_NPU_LAYER_LOCKS=1
```

Before any PC model load, verify both startup configuration markers
(version=3, enabled=1). Also check the existing LOCK_POLICY line:
`scope=PER_SESSION sessions=4 compute=SERIAL status=READY compute_lock=REGION graph_trace_version=3`
or `compute_lock=LAYER` for D. Hexagon's existing registry startup line
also carries `graph_trace_version=3`. If either is absent, stop: inspect
the executable and actual mapped libraries (`/proc/<pid>/maps`), not
merely the package build directory.

The new layer mode takes only one Session mutex during the execution of
a layer and releases it after side-input restoration, compute, backend
sync, host output copy and KV progress update have completed. The single
compute worker still executes layers and chunks in their original order.
Per-session preparation remains serialized with compute on that session;
other sessions may progress. Preparation's existing priority-yield rule
is unchanged. No new fairness policy or extra Scratch bank is enabled.

A separate shared RUN lifetime lock protects the chain and Plan
registration from destructive transitions. RUN begin/end, early weights
(including reset/mapping) and independent profiling take it exclusively.
Lock order is lifetime before device mutexes before graph/metadata locks;
the selected compute job is rechecked after obtaining the lifetime guard.
The normal RUN protocol must still wait for all work before teardown;
failure/cancellation and repeated RUNs must be tested before wider use.

For a matched 192-token diagnostic, use the one-row dynamic Full Cycle
`requests.jsonl` from the earlier successful 1855-token anchor run.
Keep its sibling `server-run-config.json`; the harness validates the model,
dataset, layout, Profile, request status and source planner mode. Use the
same PC command for both arms (separate --out paths), adding:

```sh
--all50 --per-request-chunks --limit 1 --no-mmap \
--replay-chunks-from /path/to/reference/requests.jsonl --diagnostic-prefix-replay
```

This explicit opt-in accepts the first anchor row or a full 50-row source.
Existing full-suite ablation replay still requires all 50 rows. Compare the
actual Phone chunk count and token widths as well as planned XC/XG/XP;
do not compare different chunk shapes or pretend replay is a dynamic search.

For each fresh process collect the full phone log and PC output. Analyze
with the existing script. LAYER mode also prints per-layer
`event=COMPUTE_LAYER_LOCK` (wait_ms, hold_ms, status) when timeline/trace
is enabled; with 21 layers and 10 chunks, expect 210 PASS records, with
zero in REGION mode. Use same-run region-ready timings and initial/relock
wait totals from HTP_PRECOMPILE (its wall_ms is cumulative from region
start, not a per-layer duration). Check RUN_END, all task completions and
output parity, then compare observed overlap and end-to-end latency.
The sum of graph-prep lock waits is not an end-to-end latency reduction.

For eventual performance A/B, repeat on fresh processes with both trace
flags set to 0; keep all other configuration unchanged. Later compare
session scratch 0/1 as a separate factor (with QWEN3_SHARED_SCRATCH=1).
