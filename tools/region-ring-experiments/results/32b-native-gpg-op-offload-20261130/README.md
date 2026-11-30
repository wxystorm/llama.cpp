# Qwen3-32B: native GPG operator-offload ablation (2026-11-30)

## Provenance and configuration

- Ablation source: uploaded `ALL50_UNIQUE` server-probe transcript, fingerprint `66bacc03ce34`, 50/50 unique prompts; the longest prompt is run first. All 50 rows report prefill metrics and nonzero CUDA splits with `status=OBSERVED`. These are performance observations, not an independent logits-correctness validation.
- Code reference: [`74c24ef`](https://github.com/wxystorm/llama.cpp/commit/74c24ef966dabbbe8b4e13c05e9cef71a92e24fe).
- Full Cycle reference: [reference-32b-main50-20261127.csv](../../reference-32b-main50-20261127.csv), blob `421aa52db746e70d104ac6742f583de37ee065a1`, 50 PASS rows, layout `G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7`.
- Model: Qwen3-32B-Q4_K_M, 64 layers. Native logical layout `PC36,P21,PC7`; physical residency `C34,G2,P21,G7` (34 CPU, 9 CUDA, 21 phone layers). Server uses `-ngl 10 --fit off --op-offload`; the residency log, not the CLI count, establishes the 9 CUDA-resident transformer layers.
- Native configuration: `gpu_banks=0 weight_stream=0 native_fit=PRELOAD cpu_operator_offload=1 native_chunk_search=OFF_REFERENCE_LOOKUP`. No GPU weight streaming or dual-bank prefetch; CPU-resident regions can execute CUDA operators through the mixed scheduler.
- `XC=XG`; per-prompt XG/XP and actual tail widths replay the archived Full Cycle plan; request search disabled. All 50 prompt names, token counts, cache counts, XG/XP and actual XG/XP match the reference exactly. Both have zero cached prompt tokens.
- Server settings: context/batch/ubatch 2048, 8 threads, parallel 1, no continuous batching, no prompt cache, cache RAM 0, no context shift, no warmup, no mmap, flash attention on, tensor split; delay 5 seconds.

## Files and aggregation

- [per-prompt.csv](per-prompt.csv): the 50 observed native rows and paired Full Cycle reference rows, including split counters and planner timing; local endpoint/path and full terminal command omitted.
- [group-summary.csv](group-summary.csv): five length groups and overall results, reproducible from the paired rows.
- Arithmetic means of reported per-request TPS and prefill milliseconds, **all 10 prompts per group and all 50 overall**. No trimming, exclusions or outlier removal. Relative group values are ratios of group means, not averages of per-prompt ratios.
- Full TPS gain = (mean Full / mean native - 1) x 100%; ablation TPS drop = (1 - mean native / mean Full) x 100%; Full latency reduction = (1 - mean Full ms / mean native ms) x 100%.

| Group | N | Native TPS | Full TPS | Delta TPS | Full gain (%) | Ablation drop (%) | Native ms | Full ms | Full latency reduction (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 10 | 16.880 | 51.788 | 34.908 | 206.80 | 67.40 | 5873.13 | 1811.91 | 69.15 |
| 128 | 10 | 40.830 | 92.628 | 51.798 | 126.86 | 55.92 | 5243.90 | 2191.04 | 58.22 |
| 256 | 10 | 67.963 | 114.909 | 46.946 | 69.08 | 40.86 | 4806.88 | 2839.66 | 40.93 |
| 512 | 10 | 108.434 | 150.018 | 41.584 | 38.35 | 27.72 | 7371.71 | 5331.34 | 27.68 |
| 1024 | 10 | 123.655 | 152.563 | 28.908 | 23.38 | 18.95 | 10586.55 | 8628.72 | 18.49 |
| overall | 50 | 71.552 | 112.381 | 40.829 | 57.06 | 36.33 | 6776.43 | 4160.53 | 38.60 |

Full Cycle has higher reported TPS on 50/50 matched prompts and lower prefill latency on 50/50.

## Interpretation and limitations

This is an overall GPU weight-management mechanism ablation (native operator offload replacing GPU weight streaming), not an isolated prefetch or dual-bank ablation. The physical layer layout and PC execution constraints also differ: CPU/GPU region boundaries remain and mixed/native CUDA execution shares PC backend serialization. The native arm is given the reference XG/XP and does not perform the Full Cycle's request-time dynamic search, so the experiment does not isolate the impact of planner search or an individual runtime mechanism. Split counts verify CUDA execution is observed, but do not measure CUDA FLOPs or timing. No inference-correctness or repeated-run variance claims are made.

The table uses the recorded prefill metric as-is; planner_ms is archived separately and is not added/subtracted again.
