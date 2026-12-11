# Decode Logit Lens — ShareGPT50

Base: 25d2ce73cf339d99311055b9d16e4f4931457dba. The existing inference path and its final greedy output stay intact. The graph probe is enabled only by LLAMA_LOGIT_LENS=1 (set automatically by llama-logit-lens). Supported GGUF architectures: qwen3, qwen3moe, llama, including Mistral models that use llama architecture.

## Measurement

- Load prompt_N_NN.txt from the existing ShareGPT50 directory (no copied dataset). The filename N identifies its original length bucket, not necessarily its actual token count for another tokenizer.
- Default reads the file as-is. Use --chat only if the text is a raw user message requiring a chat template. Do not double-template; keep the same mode for all experiments.
- One request at a time, independent KV cache. Use the full model's raw greedy argmax at each step. Do not apply repetition/temperature/top-p samplers. Exclude the first prediction from prefill: feed it into a one-token decode, then measure the next prediction.
- At depths ceil(L/2), ceil(L/2)+4, ... and L, retain the residual stream after each complete block. Concatenate the selected single-token hidden states along the batch dimension; apply the original final RMSNorm and the original LM Head once to the batch. Ordinary final logits are computed separately and remain the source of the true next token.
- Save the target token's exact vocabulary rank per depth, breaking ties by the smaller token ID. K is a postprocessing choice: 1,2,4,8,16,32,64. Ranks above 64 remain available.
- Default 128 actual one-token decode steps per prompt, stopping on EOG (first prefill token not counted). --limit N picks prompts round-robin across the buckets. --limit 0 uses all files. Log actual prompt token count and steps. Include EOG predictions by default, optionally exclude them in summarizer.
- The probe's extra projection and scheduler callback are instrumentation; DO NOT use this runtime as a normal or speculative decode latency benchmark.

## Build (WSL)

```bash
cd /mnt/e/llama/llama-official
cmake -S . -B build-logit-lens -DGGML_CUDA=ON -DLLAMA_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-logit-lens --target llama-logit-lens -j8
```

## Smoke test

```bash
set -o pipefail
BIN=./build-logit-lens/bin/llama-logit-lens
DATA=/mnt/e/llama/datasets/sharegpt/sharegpt50_short
M=/mnt/d/models/Qwen3-14B-Q4_K_M.gguf
OUT=results/logit-lens
mkdir -p "$OUT"

"$BIN" -m "$M" -ngl 12 -c 4096 -t 8 --prompt-dir "$DATA" --tag qwen3-14b-q4km \
  --limit 5 --n-predict 8 --out "$OUT/smoke.csv" 2>&1 | tee "$OUT/smoke.log"
"$BIN" -m "$M" -ngl 12 -c 4096 -t 8 --prompt-dir "$DATA" --tag qwen3-14b-q4km \
  --limit 5 --n-predict 8 --baseline --out "$OUT/smoke-baseline.csv" 2>&1 | tee "$OUT/smoke-baseline.log"
python3 examples/logit-lens/summarize.py "$OUT/smoke.csv" \
  --baseline "$OUT/smoke-baseline.csv" --out-dir "$OUT/smoke-summary"
```

Use actual model path and GPU layers. If OOM, reduce -ngl. GPU/CPU offload, context, threads, chat mode must match between probe and baseline. Check that final_control_mismatch=0, final-layer hit@1=100%, baseline token mismatches=0, unmatched positions=0, and max_final_delta is small. Batched vs single-token LM Head can have numerical differences; if a final token differs, stop and investigate. A successful compile is not a substitute for this test. The program refuses to overwrite CSV files.

## Full experiment

```bash
"$BIN" -m "$M" -ngl 12 -c 4096 -t 8 --prompt-dir "$DATA" --tag qwen3-14b-q4km \
  --n-predict 128 --limit 0 --out "$OUT/qwen3-14b.csv" 2>&1 | tee "$OUT/qwen3-14b.log"
python3 examples/logit-lens/summarize.py "$OUT/qwen3-14b.csv" --out-dir "$OUT/qwen3-14b-summary"
```

Repeat with distinct tags/output names for other models. Check logs for successful completion and actual counts before summarizing. For cross-model analysis pass multiple completed probe CSVs; optionally supply their matching --baseline CSVs for validation. Coverage includes token-weighted and prompt-weighted hit rates, actual context size, rank percentiles, and smallest measured K reaching 90/95/99%. Per-prompt and per-bucket results are preserved. An answer that terminates at prefill has zero decode positions and is reported in the run log, not the coverage CSV.


## llama-server (original HTTP request scripts, Windows PowerShell)

Build the standard server target in the same experiment branch. No changes to request JSON or client scripts are required.

```powershell
cmake --build build-logit-lens-win --config Release --target llama-server -j 8
$OUT = ".\results\logit-lens"
New-Item -ItemType Directory -Force $OUT | Out-Null
$env:LLAMA_LOGIT_LENS_CSV = (Join-Path (Resolve-Path $OUT).Path "qwen3-14b-server.csv")
$env:LLAMA_LOGIT_LENS_TAG = "qwen3-14b-server"
& .\build-logit-lens-win\bin\Release\llama-server.exe -m D:\models\Qwen3-14B-Q4_K_M.gguf -ngl 12 -c 4096 -b 2048 -ub 2048 -t 8 --parallel 1 --no-cont-batching --no-cache-prompt --no-context-shift --temp 0 --port 8080
```

Use your actual model path, VRAM settings, port and existing request script. For greedy comparison ensure the actual request does not override temperature or apply other sampling penalties. For a sampled run use a different tag and report the actual sampling settings. Probe records the token selected by the real sampler, not a separate greedy prediction. No speculative decoding or multimodal/embedding requests. One active sequence only; backend sampling is disabled in measurement mode to retain raw logits. Server samples the first next token from prefill but excludes it: a request with n_predict=128 produces up to 127 measured positions (129 generates up to 128). Stop on EOS and do not force padding.

The batch LM Head projection is exported through the normal asynchronous decode output path, without the standalone eval callback. Server timing still includes instrumentation, so it is not a normal decode or speculative speed benchmark. The CSV saves request_id, chronological request_number, actual prompt_tokens, raw_final_top1 and ranks. No guess at dataset filename: match request_number against the client's order when requests are sequential and there are no retries or extra generation requests. To group by original length buckets use the existing client's prompt/request log; server rows use category=server.

After all requests finish, in another PowerShell (or after stopping server):

```powershell
python .\examples\logit-lens\summarize.py ".\results\logit-lens\qwen3-14b-server.csv" --out-dir ".\results\logit-lens\qwen3-14b-server-summary"
```

The summarizer independently checks final raw argmax agreement. With non-greedy sampling, the final layer's sampled-token hit@1 need not be 100%. CSV has one row per depth per generated position; request completion flushes the file. Do not reuse an existing output path. When restarting normal inference remove the variables: `Remove-Item Env:LLAMA_LOGIT_LENS_CSV, Env:LLAMA_LOGIT_LENS_TAG -ErrorAction SilentlyContinue`.


## Per-layer hidden-state geometry (no extra LM Head)

Use the same runner with `--mode layer-sim`. This exports the input residual stream h0 and the output of every Transformer block for one-token Decode, then computes cosine similarity to adjacent and final states, relative L2 update, norm, and progress toward final-state cosine. The ordinary output head remains intact; no intermediate vocabulary projections are run. These geometry metrics do not themselves measure information or causal layer importance.

```powershell
python -u .\examples\logit-lens\run_sharegpt50.py `
  --mode layer-sim `
  --server-exe ".\build-logit-lens-win\bin\Release\llama-server.exe" `
  --model "D:\models\Qwen3-14B-Q4_K_M.gguf" `
  --prompt-dir "E:\llama\datasets\sharegpt\sharegpt50_short" `
  --out ".\results\logit-lens\qwen3-14b-layer-sim" `
  --ngl 12 --ctx 4096 --batch 2048 --ubatch 2048 --threads 8 `
  --port 18080 --per-group 2 --n-predict 33
```

This measures up to 320 actual Decode positions per model (10 prompts, 32 positions). Use a new output directory for every run. Results: `layer_similarity.csv` (raw), `layer_similarity_labeled.csv` (dataset filenames), `summary/by_layer.csv` (ALL and by bucket, means and percentiles), `summary/by_prompt.csv`, and `summary/checks.csv`. Final-layer cosine with itself must be 1. That check and full layer counts validate the metric pipeline, not generation equivalence. Compare against prior no-probe output tokens if needed. Rank mode is unchanged when `--mode` is omitted.


## Attention / FFN sublayer probe

Use `--mode sublayer` with the same runner. At every one-token Decode position collect h0, post-attention residual ("ffn_inp") and post-FFN residual ("l_out") for all blocks. The geometry is computed between consecutive sublayer boundaries and against the original final hidden state. Additionally project both boundaries of the final 8 blocks, plus the preceding block's output, through the original final RMSNorm + LM Head in a single batch. The normal decoder and its sampling path are unchanged. Exact sampled-token ranks, not ground-truth labels, are recorded. Sampled-token ranks and final argmax differences are reported separately; the latter are retained as explicit warnings.

Start with `--per-group 1 --n-predict 33` (5 prompts, up to 160 decode positions). Results: `sublayer.csv`, `sublayer_labeled.csv`, `summary/by_sublayer.csv` (all blocks), `summary/rank_by_sublayer.csv` (tail), and `summary/checks.csv`. Rank summary reports hit rates and paired new-hit/lost-hit fractions for each K between successive tail boundaries. Relative change and cosine proximity are descriptive, not causal measures of a sublayer's necessity. The auxiliary projection adds compute; timing is not a normal decoder benchmark. Existing rank and layer-sim modes remain unchanged.

## Training-free skip-tail probe (dense Qwen3)

Run the existing server runner with `--mode skip-tail --per-group 1 --n-predict 33`. One ordinary greedy decode supplies true target tokens and historical KV. At depth d (for 64 blocks: 30, 40, 48, 52, 56, 60, 62), compare three predictions: `direct` (original final RMSNorm and LM Head), `tail_ffn` (original last two FFN RMSNorm/FFN/residual updates), and `tail_full` (original last two full Transformer blocks). The latter reads private copies of original historical KV and replaces just the current token's K/V with its own computed values. These copies never write the real KV. All outputs share one batched final projection; the ordinary model independently produces the sampled token. The d=L-2/full-tail and true_final paths are numerical controls. The runner uses a unified single stream and F16 KV; this initial mode is dense Qwen3 only. This is an oracle-history accuracy experiment, not an actual speculative speed benchmark or a measurement of communication costs. The probe adds compute and temporary KV allocations.

Output: `skip_tail_labeled.csv`, `summary/by_depth_path.csv` (hit rates, P95, paired gains/losses vs direct), and `summary/checks.csv` (raw/batched control discrepancies). Inspect no-skip controls before interpreting early skip paths. Use a new output directory per run.

### Extended skip-tail experiment

Use `--mode skip-tail --tail-layers 3 --per-group 2 --n-predict 33` for up to 320 measured Decode positions across ten prompts. For 64 layers the start depths are 30, 40, 48, 52, 56, 60, and 61 (no-skip control). In addition to the previous three paths, `tail_attn` runs only the chosen final attention sublayers, with their original attention normalization, Q/K/V, RoPE, output projection and residual updates; no FFN. `tail_full` runs the full chosen tail. Both attention paths use verified historical KV and independent copies for the current token. `--tail-layers 2` is still available (default). K remains 1, 2, 4, 8, 16, 32, and 64. The output includes the tail length and an additional `FIRST_PER_GROUP` summary category for the original five prompts. The summarizer accepts earlier two-layer CSVs as well.

### Four-layer tail experiment

Use `--mode skip-tail --tail-layers 4 --per-group 2 --n-predict 33` with a fresh output directory for a matched comparison with the three-layer run. For Qwen3-32B (64 layers), probe depths are 30, 40, 48, 52, 56 and 60 (no-skip full-tail control); the retained tail comprises layers 61–64. The four paths and K values are unchanged. The full model still generates the reference sequence; the probe uses its verified history and does not measure end-to-end speculative latency. Both runs can be passed to `summarize_skip_tail.py` together to report each tail length separately.

### Mixed attention/full tail

Add `--tail-mixed` to `--mode skip-tail --tail-layers 4` to record one additional path (`tail_attn2_full2`): the first two of the final four blocks run attention with residual only, then the final two blocks run attention and FFN normally (Qwen3-32B: A61, A62, A63/F63, A64/F64). The mixed branch shares the first three attention evaluations with the attention-only probe, uses verified historical KV and private current-token KV, and leaves the ordinary generation unchanged. The four existing paths, controls, depths and K values are retained. Use a fresh output directory; previous CSV files remain supported when summarized separately.

### Six-layer mixed tail

Use `--mode skip-tail --tail-layers 6 --tail-mixed` to add `tail_attn4_full2`: attention only in layers L-5 through L-2, then both attention and FFN in layers L-1 and L. For Qwen3-32B the tail spans layers 59–64 and the start depths are 30, 40, 48, 52, 56, 58 (no-skip full-tail control). The four baseline paths and K values are unchanged, and the mixed path reuses its first five attention evaluations with the attention-only probe. Use the same prompt and generation length settings as the earlier run for a matched comparison.

### Eight-layer mixed tail with additional depths

Use `--mode skip-tail --tail-layers 8 --tail-mixed` to measure `tail_attn6_full2`: attention only in layers L-7 through L-2, then the last two full layers. For Qwen3-32B the tail spans layers 57–64. Probe depths are 30, 36, 40, 44, 48, 52 and 56 (no-skip full-tail control). The two extra depths apply only to tail length 8; old 2/3/4/6-tail CSVs retain their original expected depths. All five paths use the same reference token sequence and private current-token KV; no PC/phone partition changes are made.

## Isolated CUDA stage batch profiling (dense Qwen3)

`llama-gpu-stage-bench` loads only the requested first N Transformer blocks
from the original GGUF, directly into CUDA0. The official scheduler requires
a CPU backend handle for bookkeeping, but all graph inputs and nodes are
explicitly assigned to CUDA0 and verified as one CUDA split (no CPU compute
or fallback). No llama context, embedding or LM head is used. This deliberately avoids automatic
CPU op offload and the 6 GiB GPU's inability to hold all of Qwen3-32B.
The Qwen3 attention width uses head_count * head_dim (not hidden_size).

Build `llama-gpu-stage-bench` with GGML_CUDA=ON and LLAMA_BUILD_EXAMPLES=ON.
For example, on Windows from this repository:

```powershell
cmake --build build-logit-lens-win --config Release --target llama-gpu-stage-bench -j 8
.\build-logit-lens-win\bin\Release\llama-gpu-stage-bench.exe --model E:\llama\models\Qwen3-32B-Q4_K_M.gguf --layers 8 --batch 4 --kv 512 --warmups 3 --repeats 20
```

The benchmark uses a deterministic synthetic hidden-state input and populated
F16 historical K/V, causal attention over consecutive token positions and real
quantized weights. `--kv` is the **total attention read span**, including the
current batch, fixed at a multiple of 256 to hold the KV tensor geometry
constant across batch sizes; the history has `kv - batch` positions.
The timed interval starts after weights, KV, graph and inputs are prepared,
and includes synchronized device execution of all N layers, including KV
writes. It excludes disk reads, weight upload, input upload, and output
readback. CSV fields report median/p90/min/max latency, resident weight/KV/
workspace bytes, file read time and synchronous weight upload time separately.
These are synthetic single-sequence forward timings, not independent
speculative-branch timings or a full-system dual-bank transfer benchmark.

For debugging a CUDA illegal memory access, the tool reports its current
phase on stderr; `--trace` instead executes one operator at a time with
synchronization and prints each operator before/after execution. It produces
no performance samples. If necessary, run a separate process with
`GGML_CUDA_DISABLE_FUSION=1`, `GGML_CUDA_DISABLE_GRAPHS=1` and/or
`CUDA_LAUNCH_BLOCKING=1`. Remove these environment variables before the
normal benchmark. The scheduler records CUDA fusion allocation dependencies
before allocating graph workspace; synthetic input buffers are kept live and
refreshed outside every measured forward.
