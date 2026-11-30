# Phone graph preparation / compute interference trace

This diagnostic branch is based on `475023d` (session-scoped scratch reuse).
It does not alter the global Planner, chunk sizes, buffer ownership, graph UID
policy, lock acquisition order, or execution scheduling.

## Run

Rebuild and install the existing Android phone package (both the RPC and
Hexagon libraries have changed). Keep the validated Full Cycle PC command,
layout, profile, HTP session count and phone environment. Enable only:

```sh
export GGML_RPC_PHONE_GRAPH_PREP_TRACE=1
export GGML_RPC_PHONE_CHUNK_TIMELINE=1
```

Startup must show both `[PHONE_GRAPH_TRACE_CONFIG] component=RPC version=2` and
`component=HEXAGON version=2`, with `enabled=1`. Do not start an expensive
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
* A compute region can hold multiple session mutexes throughout the chain
  and publication. Final release timestamps are sampled just after the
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
  disabled, and run performance ablations without tracing. No correctness
  or speed improvement is claimed by this diagnostic-only branch.

## Suggested A/B

Keep the layout/chunk policy and all other options fixed. First collect a
trace with `GGML_RPC_PHONE_NPU_SESSION_SCRATCH=1`, then repeat with
`GGML_RPC_PHONE_NPU_SESSION_SCRATCH=0` and
`GGML_RPC_PHONE_QWEN3_SHARED_SCRATCH=1`. The latter retains layer-level
scratch reuse. Use fresh processes for comparable allocation behavior.
Validate output correctness and observed timing before changing lock
granularity or adding arena slots.
