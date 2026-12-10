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
