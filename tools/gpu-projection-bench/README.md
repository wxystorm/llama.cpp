# Qwen3-32B GPU projection benchmark

Build the explicit target in a CUDA build with LLAMA_BUILD_TOOLS=ON.
Use a single-file dense Qwen3-32B GGUF and a new output filename.

```powershell
cmake -S . -B build-cuda -DGGML_CUDA=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build build-cuda --config Release --target llama-gpu-projection-bench -j 8
$exe = (Get-ChildItem build-cuda/bin -Recurse -Filter llama-gpu-projection-bench.exe | Select-Object -First 1).FullName
$model = 'E:\models\Qwen3-32B-Q4_K_M.gguf'
& $exe $model smoke.csv 0 192 '0,25' 2 5
& $exe $model gpu.csv '0,1' '128,192,256,512,1024' '0,10,20,25,30,40,50' 2 5 CUDA0
```

Arguments after the CSV path are optional, in order: zero-based layers (default 0),
token counts, hypothetical phone percentages, warmups, repeats, device.
The full example uses the defaults except for the layers. Quote comma lists in PowerShell.
The smoke test produces 12 data rows. Check the process exit code before using a CSV.
Rows are flushed individually, so an interrupted sweep leaves partial results.

Each layer uses its actual GGUF weight types. Check weight_type for Q4_K vs Q6_K.
Only the GPU runs. A phone share of 25 leaves 19200 of 25600 FFN channels on GPU.
Gate and up keep the first output rows. Down keeps the matching quantized blocks
from every input row. Attention projections always run at full width.
Inputs are deterministic synthetic FP32 activations.

Times are synchronized host milliseconds per ggml CUDA graph with resident weights.
The ffn_chain graph computes gate, up, SwiGLU and down together. Its k and n
are the block input and output widths. Compare its median against the same
layer and token count at phone_pct=0. Do not add the standalone timings to it.
No residual add, RMSNorm, attention scores, weight transfer, RPC or hidden-state
streaming is timed. The output RMS check catches zero and non-finite results only.
The phone down benchmark may include a fused residual add.

## Android HTP companion

From the repo root, with the existing Android Hexagon CMake cache, run
`bash tools/gpu-projection-bench/package-htp.sh`. Copy build-phone-npu/ffn-htp.tar.gz
to Termux, extract it into a fresh private directory and run
`bash run-htp.sh "$HOME/models/Qwen3-32B-Q4_K_M.gguf"` there.
Add a second argument `smoke` for the short check only. With no arguments the script
looks for exactly one matching GGUF under ~/models. Use the same file as for CUDA.
Run with the phone RPC server stopped. This is a one-session HTP0 measurement.

The CLI follows the CUDA argument order. HTP accepts phone_pct 1 through 100.
It reads the remaining gate/up rows and the remaining K blocks of each down row.
npu_ff is the local intermediate width. Inputs are synthetic. HTP times only FFN,
with the same graph boundaries and no residual add. There is no CPU fallback.
At a matching layer, token count and share, compare ffn_chain on each device
against GPU phone_pct=0. The extra 5 and 15 percent rows need matching CUDA runs.
No network transfer, joint execution or end-to-end speedup is measured.
