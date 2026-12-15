# Dual llama CPU pilot for dense Qwen3

One process per endpoint, one request per connection. The phone runs token embedding and blocks [0,K) on CPU. The PC tokenizes raw text, sends token IDs, feeds returned unnormalized FP32 hidden rows into blocks [K,N), and runs the output head and greedy sampling. Both ranks open identical local GGUF files and create independent llama contexts with KV storage filtered to their own blocks. Nonlocal block tensors are skipped. The PC also maps the token embedding table for the standard dual-input graph and tied output support. This is a fixed split, with no ring planner, HTP, RPC or async prebuild.

## Build

Use a fresh build directory on each endpoint. Rebuild libllama and its clients together because llama_model_params has a new field. Start with a clean shell without Region Ring or hybrid environment overrides.

Android Termux with CMake, clang and make installed, or Linux:

```sh
cmake -S . -B build-dual -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_RPC=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build-dual --target llama-dual -j 4
```

Windows PowerShell with a Visual Studio generator:

```powershell
cmake -S . -B build-dual -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_RPC=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build-dual --config Release --target llama-dual -j 6
```

Optional CUDA on PC only: configure a separate build with -DGGML_CUDA=ON and set NGL to the desired number of final blocks (at most N-K). First validate with NGL=0.

## Smoke test

```sh
python3 tools/dual-llama/smoke.py ./build-dual/bin/llama-dual
```

On Windows pass .\\build-dual\\bin\\Release\\llama-dual.exe. The test generates a tiny deterministic F32 GGUF, launches both roles locally at three splits, compares all vocabulary logits at each chunk end and decode step against an unsplit CPU context, and checks rejection of a mismatched split. For manual two-device testing, generate the same file with `python3 tools/dual-llama/tiny.py tiny.gguf` and copy it to both endpoints. Use K=2 for that file.

## Run

```text
llama-dual phone MODEL K BIND_IP PORT THREADS
llama-dual pc MODEL K PHONE_IP PORT THREADS NGL PREDICT PROMPT [--check]
```

Use a private trusted connection. The socket has no authentication or encryption. With USB forwarding, run on PC:

```powershell
adb forward tcp:19621 tcp:19621
```

Start the Termux worker and wait for DUAL_READY:

```sh
./build-dual/bin/llama-dual phone "$HOME/models/Qwen3-32B-Q4_K_M.gguf" 4 127.0.0.1 19621 6
```

Then on PC:

```powershell
.\\build-dual\\bin\\Release\\llama-dual.exe pc E:\\llama\\models\\Qwen3-32B-Q4_K_M.gguf 4 127.0.0.1 19621 8 0 4 "The capital of France is"
```

For LAN use the phone's local IPv4 on both sides instead of loopback and skip adb. Use the exact same model on both ends. The handshake checks dimensions, size and split, not a file hash. The first test should use a small model. The optional --check loads a second full CPU model on PC and requires relative L2 <= 1e-4. It is intended for local CPU regression, not different quantization kernels across hardware.

Context capacity is 2048, chunk size 128, one sequence, greedy generation, no chat template. DUAL_DONE reports processed positions (the last sampled ID is not fed back). Restart the worker per prompt. Remove the forwarding rule when finished with `adb forward --remove tcp:19621`.
