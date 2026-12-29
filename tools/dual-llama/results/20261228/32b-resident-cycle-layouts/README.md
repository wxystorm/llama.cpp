# Qwen3-32B Q4_K_M: resident Layer placement (2026-12-28)

Same 10 ShareGPT prompt_1024 requests in each measured configuration.
GPU=16, CPU=24, phone HTP=24 transformer layers. G denotes the combined
PC region; ngl specifies the CUDA-resident counts per PC region, followed
by the zero-layer CPU LM head. Fixed equal PC/phone chunk sizes, resident
weights, no Bank streaming, no asynchronous weight prefetch, no Planner,
no tail coalescing. The latest contiguous-split rerun is the reference.

| Variant | Layout | ngl |
| --- | --- | --- |
| continuous | G40,P24 | 16,0 |
| cycle-2 | G20,P12,G20,P12 | 8,8,0 |
| cycle-4 | G10,P6,G10,P6,G10,P6,G10,P6 | 4,4,4,4,0 |
| cycle-4-nonuniform | G8,P4,G12,P8,G12,P8,G8,P4 | 3,5,5,3,0 |

Chunk 128 and 256 were measured for the first three layouts; the
nonuniform layout was measured only at 256. 70 formal requests total,
excluding one warmup per configuration; no formal samples were removed.
Prompt names, token counts and SHA-256 hashes match across all groups.

- requests.csv: per-request Prefill wall latency and throughput, allocation,
  and timing ratios; summary.csv: arithmetic means over 10 requests.
- pc_phone_compute_ratio: PC / phone mean compute time per complete chunk,
  excluding the first and partial tail chunks; PC aggregates GPU and CPU.
- pc_phone_overlap_ratio: intersection of PC and phone compute intervals
  divided by Prefill wall time.
- comm_compute_overlap_ratio: fraction of measured socket-service time
  overlapping PC or phone compute; not physical link utilization.
- pc_idle_ratio, phone_idle_ratio: local compute idle time divided by
  Prefill wall time; includes communication and waits, not hardware power idle.
- phone_first_compute_ms: elapsed time to the first phone compute interval.
- pc_tail_drain_ms: time from the last PC Transformer compute completion
  (excluding the CPU LM head) to the Prefill wall-time endpoint, including
  remaining phone work, transfers and final head. This is a tail-drain
  proxy, not necessarily time with the PC completely idle.
- pc_tail_drain_ratio: pc_tail_drain_ms divided by Prefill wall time;
  the summary averages per-request ratios.
- last_chunk_entry_to_end_ms: time from the last chunk starting the first
  PC region to the Prefill endpoint; depends on injection timing and is
  not directly a measure of idle bubbles.
- last_transformer_overlap_to_end_ms: time from the end of the last
  intersection of PC Transformer compute (excluding the head) and phone
  compute to the Prefill endpoint, using aligned clocks.
- clock_uncertainty_ms: half-width of the causal clock-offset bound;
  all 70 measured requests had valid clock alignment.

Sources: resident-p24-c1-formal-again-1.zip (latest rerun),
resident-p24-c2-formal.zip, resident-p24-c4-formal.zip,
resident-p24-c4-short-ends.zip and corresponding phone logs.
Cumulative compute times and raw timeline traces are not included.
