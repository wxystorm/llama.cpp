# Dual llama for dense Qwen3

One process per endpoint, one request per connection. The phone runs token embedding and blocks [0,K) on CPU or HTP. The PC tokenizes raw text, sends token IDs, feeds returned unnormalized FP32 hidden rows into blocks [K,N), and runs the output head and greedy sampling. Both ranks open identical local GGUF files and create independent llama contexts with KV storage filtered to their own blocks. Nonlocal block tensors are skipped. The PC also maps the token embedding table for the standard dual-input graph and tied output support. This is a fixed split, with no ring planner, RPC or async prebuild.

## Build

Use a fresh build directory on each endpoint. Rebuild libllama and its clients together because llama_model_params has a new field. Start with a clean shell without Region Ring or hybrid environment overrides.

Android Termux with CMake, clang and make installed, or Linux:

```sh
cmake -S . -B build-dual -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=OFF -DGGML_RPC=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build-dual --target llama-dual -j 4
```

Windows PowerShell with a Visual Studio generator:

```powershell
cmake -S . -B build-dual -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=OFF -DGGML_RPC=OFF -DBUILD_SHARED_LIBS=OFF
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
llama-dual phone MODEL K BIND_IP PORT THREADS [--htp SESSIONS]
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

## CUDA PC with either CPU or Hexagon phone

Windows (Visual Studio, CUDA Toolkit):

```powershell
cmake -S . -B build-dual-cuda -DGGML_CUDA=ON -DGGML_RPC=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build-dual-cuda --config Release --target llama-dual -j 6
```

For CPU phone use the existing Termux command with the phone's LAN IPv4.
For HTP, cross-compile in the Snapdragon SDK environment with ANDROID_NDK_ROOT,
HEXAGON_SDK_ROOT and HEXAGON_TOOLS_ROOT set. Use the matching v79 DSP library
for Snapdragon 8 Elite. Place the GGUF at the example path or substitute yours.

```sh
cmake --preset arm64-android-snapdragon-release -B build-dual-htp -DGGML_CUDA=OFF -DGGML_HEXAGON=ON -DGGML_OPENCL=OFF -DGGML_RPC=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF -DANDROID_STL=c++_static
cmake --build build-dual-htp --target llama-dual htp-v79 -j 4
adb shell mkdir -p /data/local/tmp/dual
adb push build-dual-htp/bin/llama-dual build-dual-htp/ggml/src/ggml-hexagon/libggml-htp-v79.so /data/local/tmp/dual/
adb shell 'cd /data/local/tmp/dual && chmod 755 llama-dual && LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD GGML_HEXAGON_NDEV=4 ./llama-dual phone /data/local/tmp/Qwen3-32B-Q4_K_M.gguf 4 192.168.1.100 19621 6 --htp 4'
```

Replace 192.168.1.100 on both sides with the phone LAN IPv4. After DUAL_READY:

```powershell
.\build-dual-cuda\bin\Release\llama-dual.exe pc E:\llama\models\Qwen3-32B-Q4_K_M.gguf 4 192.168.1.100 19621 8 8 4 "The capital of France is"
```

NGL=8 places blocks 56..63 on CUDA0 for 64 blocks. NGL=0 selects PC CPU.
Embedding and output weights stay on CPU. Phone --htp S uses HTP0 through
HTP(S-1) for K consecutive prefix blocks, assigning block i to floor(i*S/K).
Set GGML_HEXAGON_NDEV=S before starting the worker (1 <= S <= min(K,16)).
These are sequential layer groups with device-local KV, not simultaneous replicas.
Choose K to fit memory. There is no adaptive memory planner.
DUAL_PLAN shows requested placement. DUAL_LAYER reports actual resident
Wo, gate, up and down weight counts per accelerated block. Missing devices or
zero resident matrices fail startup. Some operators can still run on CPU.
Use GGML_HEXAGON_PROFILE=1 for DSP profiling when verifying execution.

## Timing one request

Rebuild llama-dual on both endpoints. Reuse the same DSP library. Set
`export LLAMA_DUAL_TIMING=1` in Termux and `$env:LLAMA_DUAL_TIMING="1"`
in PowerShell. Append `2> phone.log` and `2> pc.log` to the respective commands.
Keep one completed request per file, with the same mode on both endpoints.
For a reuse experiment use several full chunks (>384 prompt tokens), keeping
prompt + predict - 1 <= 2048. Avoid --check for benchmarks.

Copy phone.log to the PC and run:

```powershell
python tools/dual-llama/timing.py pc.log phone.log -o dual-timing.csv
```

- Unset or 0 disables instrumentation. Mode 1 synchronizes after dispatch
  of each graph. Mode 2 additionally synchronizes every backend split and
  reports DUAL_SPLIT. This serializes work and can change throughput.
  Use an untimed run for baseline measurements.
- DUAL_GRAPH prepare_ms includes reuse check, reset, build, scheduler graph
  allocation, input setup and other preparation. Allocation can reuse buffers.
  compute_ms covers dispatch and completion including backend transfers.
  Split execute_ms is host submit plus completion wait, not kernel-only time.
- DUAL_CHUNK local_ms includes graph execution, output retrieval and diagnostic
  logging. PC roundtrip_ms covers request send through full hidden receipt.
  first_read_ms runs from request sent to first successful recv, which may
  already include the entire reply. remaining_ms covers subsequent reads.
  Phone wait_header_ms includes peer work or initial idle time. ids_ms covers
  token receipt and validation. send_hidden_ms ends at socket acceptance.
- The CSV joins positions without subtracting timestamps from different clocks.
  exchange_residual_ms = PC roundtrip_ms - phone local_ms includes protocol,
  network and scheduling delays. Do not add it to roundtrip or sum overlapping
  send and receive times. Build + allocation percentages use summed PC chunk
  wall time, excluding between-chunk work.
- DUAL_SUMMARY uses PC elapsed time from the first request to final prompt logits,
  then to the final decode logits, including intervening sampling and logging.
  The first generated token comes from prefill. One-token prompt tails remain
  prefill. No model loading, handshake, tokenization or final sampling is timed.

## Fixed cycle prefill (experimental)

Use the same dense Qwen3 GGUF on both peers. Rebuild both executables and
libllama together after this change to llama_model_params. No DSP changes.
The existing phone/pc commands still use the original single cut.
Cycle mode has its own protocol, no planner, one prompt (1..2048 tokens),
128-token chunks and one greedy token ID. It frees PC KV after each drained
region and cannot continue decode. Use only a trusted LAN.

```text
llama-dual cycle-phone MODEL LAYOUT BIND_IP PORT THREADS SESSIONS
llama-dual cycle-pc MODEL LAYOUT PHONE_IP PORT THREADS cpu|cuda BANKS PROMPT [--check]
```

Start the phone first. Example for 64 blocks, 21 on the phone:

```bash
cd ~/package-dual
export LD_LIBRARY_PATH="$PWD:$LD_LIBRARY_PATH" ADSP_LIBRARY_PATH="$PWD" GGML_HEXAGON_NDEV=4
layout=G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7
./llama-dual cycle-phone "$HOME/models/Qwen3-32B-Q4_K_M.gguf" "$layout" 192.168.1.100 19621 6 4 2> >(tee phone-cycle.log >&2)
```

After DUAL_READY run in PowerShell (replace the IP in both commands):

```powershell
$layout = 'G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7'
$text = Get-Content -Raw -Encoding UTF8 .\prompt_1024_01.txt
.\build-dual-cuda\bin\Release\llama-dual.exe cycle-pc E:\llama\models\Qwen3-32B-Q4_K_M.gguf $layout 192.168.1.100 19621 8 cuda 2 "$text" 2> pc-cycle.log
Select-String -Path pc-cycle.log -Pattern 'CYCLE_DONE|CYCLE_LOAD|CYCLE_PLAN'
```

- G and P alternate from G to G and must cover all blocks exactly. The phone
  keeps a runner per P interval, each with its own KV and graph, sharing HTP
  devices. Use SESSIONS=0 for CPU, otherwise each P must have at least that
  many layers. Check available RAM and per-session memory. There is no auto-fit.
- The PC keeps one or two weight buffers, grows a free buffer on demand,
  and rebuilds the model metadata and context for each interval. CPU mode
  exercises the same bank allocator. CUDA uses the normal non-mmap GGUF
  loader with pinned async uploads where supported. Extra PC op offload
  is disabled for fixed placement. Use BANKS=1 for synchronous refills.
  BANKS=2 preloads G0 and G1 and starts a background G2 upload once G0
  drains. GPU overlap depends on the device, allocator and storage.
- The PC chooses the earliest executable G interval. Each socket transaction
  sends and receives FP32 hidden rows, one in flight concurrently with PC
  work. The phone enforces causal order within each interval. The cycle
  protocol checks layout, size and dimensions, not file hashes.
- Restart both peers per run. CYCLE_DONE prefill_ms starts after handshake,
  includes demand loads, context setup and teardown. Compare
  preload_plus_prefill_ms to include the first one or two PC loads.
  pc_cold_ms also includes PC tokenization and connect/handshake, excluding
  phone startup. load_sum_ms and bank_wait_ms overlap other work. Compare
  CYCLE_LOAD and CYCLE_PC intervals on the PC clock to see host overlap.
  Use CYCLE_PHONE and CYCLE_RPC for phone computation and RPC wall time.
  The older timing.py is only for single-cut logs. Leave LLAMA_DUAL_TIMING
  unset for throughput. --check adds a full CPU reference per chunk for
  small CPU tests only. Run smoke.py to cover both bank counts and mismatches.
