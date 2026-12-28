# Jupiter dual-llama baseline

This is a separate executor, not the Cycle runtime or the Ours Planner.
It ports the Jupiter experiment from
`feat/jupiter-llama33-70b-npu-mmap-20261213` at
`52d34dcf73c678fb6b7b821668a540c6a4ffffbe` to two local llama instances.

- Fixed contiguous C/G/P transformer placement; the PC ends at layer C+G
  and the Phone owns the suffix. All weights and KV stay on their owners.
  HTP sessions receive contiguous local layer groups.
- The Phone receives F32 hidden activations over a persistent TCP connection,
  constructs its own llama graphs, and processes the explicit sequence FIFO.
  The PC executes the final RMSNorm/LM head on CUDA; only the final hidden
  row returns, plus per-chunk completion acknowledgements. No RPC graph or
  weights transfer. No cycle slicing, GPU weight banks, custom layer cache,
  coalescing or independent XG/XP choice.
- Resident models/contexts across requests; clear KV between prompts.
  Context 2048, maximum microbatch supplied by the caller, Flash Attention on.
  Model/context setup and actual offline planning/calibration are outside
  formal prefill; prefill includes pipeline drain, last hidden transfer and
  final head. Both ends must rebuild the executable.
- PC CPU and GPU prefix intervals have separate local contexts. This allows
  the historical three-stage schedule without cross-device RPC; the
  two-physical-stage policy runs both intervals sequentially per chunk.
  With the CUDA backend, the CPU-weight prefix also registers CUDA with
  zero GPU-resident transformer layers, preserving llama's standard host
  tensor operation offload, KV offload and host/extra buffer defaults.
  This is not a custom weight cache. The CPU stage timer includes any
  operations and transfers actually scheduled on CUDA for that prefix.
  Local CPU/GPU hidden handoff and context graph management can differ from
  the previous single-PC-context executor. Service timers include local
  graph and tensor-host access overhead, not pure HTP/CUDA kernel timers.
- Raw UTF-8 prompt tokenization intentionally matches the current Ours
  ShareGPT50 runner (including special/BOS token handling). Older Jupiter
  runs that used chat templates must not be treated as strict token matches.

## Original DP policies

`jupiter_planner.py`, `min_chunk_profile.py` and
`native_calibration.py` are copied unchanged from the above branch.
`planning_helpers.py` retains original pure functions from
`offline_profile.py`, `run_q_sweep.py`, `run_sequence_pipeline.py`,
`refine_sequence_q.py` and `run_min_chunk_profile.py`.
Only the measurement/transport adapter changes.

- `--policy jupiter-offline-dp`: historical reusable offline profile
  (24B/32B). Same synthetic prefix grid, capacity check, throughput
  saturation proxy, b feasibility across lengths, two physical stages,
  k<=8, off-grid validation and offline table for lengths 2..2048. It
  uses max(PC local service, Phone local service) as q and does not refine
  on the benchmark prompts. Offline interpolation is not exact measurement.
- `--policy jupiter-dp`: historical 70B per-prompt DP. Measure b with
  representative prompt nearest 357 tokens, select feasible b for each
  prompt, initial q sweep, Sequence DP with 3 stages if CPU is present
  (otherwise 2), k<=16, then exact-point refinement until the chosen
  cuts are fully measured and a verification run succeeds. No fixed-Chunk
  fallback. Formal execution pipelines CPU/GPU/Phone if CPU layers exist.
- b uses synchronized local accelerator/Phone stage service as a throughput
  proxy, not hardware occupancy; no network wait included in q. Actual
  network and graph-management overhead is included in formal wall time.
- `--smoke` bypasses DP for a clearly labeled fixed-control runtime check,
  never a formal baseline. Use a different output directory for DP.
- `--resume` reuses successful exact samples and formal results only under
  the same model, executable, prompts, layout, policy and profile tag.
  Restart the Phone listener before resuming after a disconnected run.
  Do not reuse old RPC profiles. `--max-rounds 0` (default) means refine
  until measured; a finite cap fails closed without exporting a final plan.
  Calibration sample JSON, q CSVs, exact plans, logs, and formal
  requests/summary are preserved.

## Build

PC PowerShell (in the dual-llama checkout):

```powershell
cmake --build build-dual-cuda --config Release --parallel 8 --target llama-dual
```

Phone: rebuild the same target with the existing Android Hexagon/HTP
Docker cross-build configuration and deploy matching libraries and DSP
binaries. No RPC server is involved.

## Example 70B, original C64/G8/P8 layout

Phone (Termux, in the deployed binary directory):

```bash
export GGML_HEXAGON_NDEV=4
export ADSP_LIBRARY_PATH="$PWD"
export LD_PRELOAD=/system/lib64/liblzma.so
export LD_LIBRARY_PATH="$PWD:$PWD/lib:$PWD/bin:$PREFIX/lib:/vendor/lib64:/system/lib64"
export LLAMA_DUAL_TIMING=0
./llama-dual jupiter-phone ~/models/Llama-3.3-70B-Instruct-Q4_K_M.gguf 64 8 8 0.0.0.0 50053 6 4 256 2>&1 | tee phone-jupiter-70b.log
```

PC smoke (ordinary mmap, no PC resident cache):

```powershell
python .\tools\jupiter-dual\run_all50.py --exe .\build-dual-cuda\bin\Release\llama-dual.exe --model "E:\llama\models\Llama-3.3-70B-Instruct-Q4_K_M.gguf" --prompts "E:\llama\datasets\sharegpt\sharegpt50_short" --ip PHONE_IP --port 50053 --cpu 64 --gpu 8 --phone 8 --sessions 4 --max-chunk 256 --mmap --policy jupiter-dp --smoke --limit 1 --out out\jupiter-dual-70b-smoke
```

After smoke validation, restart the listener, remove `--smoke`, set
`--limit 50`, and choose a new `--out` directory. Add `--resume` only
to continue that exact run.

To rerun only the last 20 ShareGPT50 prompts on 70B, keep the original full
prompt directory and replace `--limit 50` with `--start 31 --limit 20`.
Use a fresh output directory (e.g. `out\jupiter-dual-70b-tail20`).
The Stage 2 representative prompt is still selected from all 50 prompts;
per-prompt DP and formal inference run only on the selected 20. The manifest
records the formal range and rejects a different range on `--resume`. To
resume, repeat the same command with `--resume` and restart the phone listener.
Existing output directories from the earlier script version retain their
original code fingerprint; do not modify their manifests to bypass validation.

For 14/24/32B select their verified historical
C/G/P placement on both commands, omit `--mmap` for the PC if matching the
non-mmap experiment, and select `--policy jupiter-offline-dp` for the
offline-table baseline. No placement is silently chosen by the script.

## Validation

```bash
python tools/jupiter-dual/test_loopback.py build/bin/llama-dual
```

Synthetic 7-layer Qwen3 and 80-layer Llama C64/G8/P8 CPU loopbacks cover
unequal cuts, repeated requests, two-/three-stage pipelines, mmap,
final-head reference logits, and the original offline DP table.
Real CUDA, HTP and GPU/HTP memory feasibility still require on-device smoke.
