# Dual llama for dense Qwen3 and Llama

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

Use the same dense Qwen3 or dense llama GGUF on both peers. Rebuild both executables and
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
  devices. Use SESSIONS=0 for CPU, otherwise each P uses up to SESSIONS
  devices, rotating within the full session pool even for a single layer. Check available RAM and per-session memory. There is no auto-fit.
- The PC keeps one or two weight buffers, grows a free buffer on demand,
  and rebuilds the model metadata and context for each interval. CPU mode
  exercises the same bank allocator. CUDA uses the normal non-mmap GGUF
  loader with pinned async uploads where supported. Extra PC op offload
  is disabled for fixed placement. Use BANKS=1 for synchronous refills.
  BANKS=2 preloads G0 and G1 and starts a background G2 upload once G0
  drains. GPU overlap depends on the device, allocator and storage.
- The PC chooses the earliest executable G interval. One full-duplex TCP
  connection carries FP32 hidden rows. PC send and receive use independent
  threads. Phone receive, ordered compute and send run independently. The
  phone copies outputs from the context into the owned input slot before
  reusing the graph, following the earlier P2C arena publication design.
  Both directions remain FIFO and each interval enforces causal KV order.
- Set `LLAMA_DUAL_WINDOW` **on both peers** (default 4, range 1..16).
  A window of 1 is the serial transaction control; larger windows allow
  multiple requests in flight. The new cycle protocol (CYC2) checks window,
  layout, size and dimensions, not file hashes; old cycle binaries must
  be replaced on both peers. Single-cut commands are unchanged.
- The PC preallocates one host FP32 buffer per logical chunk, reused at
  every region. The phone preallocates at most WINDOW chunk slots, reused
  from receive through compute and send. This bounds payload storage without
  blocking Drain-First when a single bank must drain before its next load.
  At hidden=5120 and 128 tokens a slot is 2.5 MiB (4 phone slots = 10 MiB,
  up to 16 PC slots = 40 MiB). Queue metadata and llama memory are extra.
  Only one phone compute worker touches llama contexts/HTP sessions.
- Restart both peers per run. CYCLE_DONE prefill_ms starts after handshake,
  includes demand loads, context setup and teardown. Compare
  preload_plus_prefill_ms to include the first one or two PC loads.
  pc_cold_ms also includes PC tokenization and connect/handshake, excluding
  phone startup. load_sum_ms and bank_wait_ms overlap other work. Compare
  CYCLE_LOAD and CYCLE_PC intervals on the PC clock to see host overlap.
  CYCLE_PHONE reports llama execution, input queue wait and output copy.
  CYCLE_PC_SEND/CYCLE_PC_RECV and CYCLE_PHONE_RX/CYCLE_PHONE_TX contain
  same-host microsecond timestamps; receive payload_us excludes waiting for
  the header. Socket send time ends when bytes are accepted by the kernel,
  not when they reach the peer. CYCLE_RPC is per-chunk latency including
  queueing on the phone; overlapping round trips must not be summed or used
  as a wall-time breakdown. CYCLE_PIPELINE reports peak in-flight credits
  and slot use. Do not subtract timestamps from different hosts.
  The older timing.py is only for single-cut logs. Leave LLAMA_DUAL_TIMING
  unset for throughput. --check adds a full CPU reference per chunk for
  small CPU tests only. Run smoke.py to cover both bank counts, windows,
  tail chunks and handshake mismatches.

Analyze a completed CYC2 run on the PC:

```powershell
python .\tools\dual-llama\cycle_timing.py pc-cycle.log phone-cycle.log -o cycle-timing.csv
```

The analyzer joins all six per-transaction markers by region and token
position and calculates same-host compute/IO overlap using interval
unions. It rejects missing or duplicate chunks. For an A/B experiment,
restart both peers with LLAMA_DUAL_WINDOW=1 and then 4 (or 2, 8, 16);
keep layout, banks, prompt and model fixed.

### CPU-resident GPU weights (opt-in A/B)

On the PC only set `LLAMA_DUAL_RESIDENT_WEIGHTS=1` before running `cycle-pc`.
The original disk-loading path remains the default (`0` or unset). The phone
command and CYC2 wire format are unchanged. Build PC `llama-dual` and its
matching llama library together.

```powershell
$env:LLAMA_DUAL_RESIDENT_WEIGHTS = '1'
$env:LLAMA_DUAL_WINDOW = '16'
```

The PC loads only its G regions into immutable CPU memory before connecting;
no Phone-region weights are added to the cache. Each Bank refill binds the
next Region model and uploads from CPU-resident tensors rather than reading
GGUF tensor data again. CUDA uses a dedicated transfer backend with two 32 MiB
pinned staging slots and events, falling back to synchronous copies when
unsupported. By default the CPU-resident path also prepares Region model/tensor
descriptors and fixed copy lists once. It allocates each Bank to its largest
assigned Region before binding any descriptors, then reuses a single uploader
(32 MiB x 2 pinned blocks) across Banks. Only Bank contents are re-uploaded;
non-Bank weights stay loaded. Contexts, KV and graph scratch are still created
and destroyed on every Region lease. Set `LLAMA_DUAL_BANK_REUSE=0` on the PC
to restore the previous CPU-resident loader for a controlled A/B test.
The ordinary mmap and file-read paths never enable this optimization.
Host RAM must accommodate all G-region weights plus the ordinary compute and
OS allocations; do not enable on a memory-constrained PC.

- `CYCLE_HOST_CACHE`: one-time CPU preload duration.
- `CYCLE_BANK_REUSE`, `CYCLE_BANK_PREPARE`, `CYCLE_BANK_CAPACITY`, and
  `DUAL_BANK_BIND`: one-time preparation and fixed Bank capacities, outside
  timed prefill. `DUAL_WEIGHT_UPLOADER` reports whether pinned staging is available.
- `DUAL_WEIGHT_COPY`: host/device bytes, staged bytes, staging copy and total
  transfer wall time for each G region. `staged_bytes=0` with nonzero GPU bytes
  indicates synchronous fallback.
- `CYCLE_LOAD`: entire Region load/rebind (metadata plus copies). Compare
  G2 onward separately from initial Bank preload. With reuse enabled,
  this measures only refilling already-bound weights and restoring padding.
- `CYCLE_DONE`: compare `prefill_ms`, `bank_wait_ms`, and
  `preload_plus_prefill_ms` separately; CPU preload is included in the last
  metric, not the timed prefill. The experiment does not assert a speedup
  until verified on physical CUDA hardware.

Run the same Prompt, layouts, Bank count and WINDOW with resident mode off
and on, restarting both peers each time. `smoke.py` covers the CPU copy path
with both Bank counts, checks numerical results against the unsplit model,
and verifies the new cache log markers. To compare the resident legacy and
reused paths with fixed chunks and exact logits fingerprints:

```sh
python tools/dual-llama/sweep_smoke.py build/bin/llama-dual --bank-reuse-ab
```

## ShareGPT50 replay: persistent PC + phone (CYC3)

Both endpoints must use a build that supports `cycle-pc-sweep` and
`cycle-phone-sweep`. Unlike CYC2 (single request), CYC3 keeps one TCP
connection, the phone region models, and the PC resident host weights and
bank buffers across all requests. Each request independently declares
`total_tokens, XG, XP`. The PC computes XG-sized token intervals, assembles
outgoing XP intervals and slices/joins returned XP intervals; the phone
computes XP-sized intervals. Both enforce in-order KV positions per region
and accept a partial final chunk. The phone clears KV between requests,
recreates contexts only when XP changes, and never reuses prompt KV.
The PC still rebuilds the region contexts as its banks rotate, including
the initial G0/G1 bank refills before each new request.

The default replay layout is G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7. The bundled
`sharegpt50-historical.csv` preserves the 50 rows from
`experiments/sharegpt40-20261111/runs/ours-32b-server-plan/per-prompt-details.csv`
at commit `84cca20460d28c82a90db27dded638c1ed63f093`. Replay **actual_xg and
actual_xp**, not planner candidates xg/xp; 14 requests have unequal
chunks. To replay a different original experiment, pass its requests.csv
with runtime_xg/runtime_xp and runtime_layout (all 50 rows must be PASS).
Historical replay does not invoke the planner. The longest anchor is first,
then groups 0, 128, 256, 512, and 1024.

Phone (Termux, HTP, from the package directory, with the same environment
that worked for cycle-phone):

```sh
export GGML_HEXAGON_NDEV=4
export ADSP_LIBRARY_PATH="$PWD"
export LD_PRELOAD=/system/lib64/liblzma.so
export LD_LIBRARY_PATH="$PWD:$PWD/lib:$PWD/bin:$PREFIX/lib:/vendor/lib64:/system/lib64"
export LLAMA_DUAL_WINDOW=16
export LLAMA_DUAL_TIMING=0
./llama-dual cycle-phone-sweep ~/models/Qwen3-32B-Q4_K_M.gguf G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7 0.0.0.0 50052 6 4 2>&1 | tee phone-all50.log
```

Once DUAL_READY appears, run on PC (PowerShell):

```powershell
python .\tools\dual-llama\run_all50.py pc --exe .\build-dual-cuda\bin\Release\llama-dual.exe --model E:\llama\models\Qwen3-32B-Q4_K_M.gguf --prompts E:\llama\datasets\sharegpt\sharegpt50_short --ip 10.169.55.47 --port 50052 --out out\dual-all50
```

Adjust the IP, paths and output directory for your setup. For an initial
smoke run use `--limit 3` with a separate output directory, then restart
the phone and run the full sweep. Defaults: resident host weights=1,
banks=2, window=16 on both peers, 5 seconds between requests. For CPU-only
testing use `--backend cpu` and phone sessions=0.
`python tools/dual-llama/run_all50.py plan` exports the historical plan
without opening a model or socket; the phone needs no CSV or prompt files.

The output includes chunk-plan.json, manifest.tsv, normalized prompt
copies, pc.log, requests.csv, requests.jsonl, and summary.csv. Per-request
results are flushed immediately; summary.csv is created on completion.
A new directory is required for each sweep. `token_count_match` is recorded
because raw-text tokenization may differ from the old server; only
compare matched prompt token counts directly. `prefill_ms` measures from
the request header until the drained final PC region; it includes phone
context setup/reset, computation, network and demand bank refills, but
not initial PC bank loads or tokenization. `preload_plus_prefill_ms`
includes initial bank loads (and the one-time PC host preload on request
1). Old-server timing scopes may differ. Phone `CYCLE_REQUEST_SETUP`
reports context setup per request; timing.py and cycle_timing.py remain
single-run analyzers, so split logs by CYCLE_REQUEST before attempting
per-request timeline analysis. Run `sweep_smoke.py` with a CPU executable
to exercise asymmetric chunks, tail intervals, repeated prompts and
request isolation. The asymmetric CPU check allows a small relative L2
deviation because changing batch shapes changes floating-point rounding;
equal-chunk CPU checks retain the original tolerance. Real CUDA/HTP
performance and compatibility must be validated on target devices.

## RPC-aligned HTP placement (placement-only A/B)

The phone's fixed-cycle modes support `LLAMA_DUAL_HTP_MAPPING=rpc`.
This matches the old RPC plan-controlled mapping: for zero-based phone
region rank `p` and layer offset `l`, select HTP `(p + l) % S`, where
`S` is the session count. Unset or `legacy` retains the previous
contiguous per-region split and cumulative rotation. The PC command,
wire protocol, layout, chunks, bank scheduling and timing are unchanged.
Rebuild the phone executable and libllama together; the existing PC
executable can be reused. On Termux, before the existing cycle-phone
or cycle-phone-sweep command:

```sh
export LLAMA_DUAL_HTP_MAPPING=rpc
```

Check `CYCLE_HTP_MAPPING mode=rpc sessions=4` and the actual
`DUAL_LAYER layer=... device=HTP...` records. For the standard 32B
G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7 layout the expected HTP sequences are
0,1,2,3; 1,2,3,0; 2,3,0,1,2; 3,0,1,2; 0,1,2,3.
Use `legacy` and restart the phone for the control experiment.
The CPU-only mapping regression can be run from the repo root:

```sh
c++ -std=c++17 tools/dual-llama/htp_mapping_test.cpp -o /tmp/dual-htp-mapping-test
/tmp/dual-htp-mapping-test
```

## Calibrated dual sweep (fixed G/P layout, live XG and XP)

Rebuild both endpoints together. The phone accepts the normal sweep command.
Use an identical layout on both ends. Example for Qwen3-14B with 40 layers,
from the Android package directory with working Hexagon libraries:

```sh
export GGML_HEXAGON_NDEV=4 LLAMA_DUAL_HTP_MAPPING=rpc LLAMA_DUAL_WINDOW=16
./llama-dual cycle-phone-sweep "$HOME/models/Qwen3-14B-Q4_K_M.gguf" G9,P1,G9,P1,G9,P1,G10 0.0.0.0 50052 6 4
```

On PC set PHONE_IP to the phone LAN address. Remove --limit 3 for all 50,
restart the phone and use a fresh output directory.

```powershell
python tools/dual-llama/run_all50.py pc --planner --layout G9,P1,G9,P1,G9,P1,G10 --exe .\build-dual-cuda\bin\Release\llama-dual.exe --model E:\llama\models\Qwen3-14B-Q4_K_M.gguf --ip $env:PHONE_IP --limit 3 --out out\dual14-smoke
```

The first prompt supplies calibration prefixes (up to four full chunks per
width, 16/24/32/64/96/128/192/256). The reserved XG=0 request header starts
a calibration pass on both peers. Each pass measures real local region calls,
bank refills and three FP32 frame echoes. It does not count as a benchmark
request. The phone discards its calibration contexts. Each launch samples
again. See profile.jsonl and pc.log for raw measurements.

The PC uses the Region Ring event DAG on the exact supplied layout and
actual prompt length. Two banks and at least 32 tokens are required. Search
uses the normal grid with 16/24 added for prompts up to 256 tokens and
2*XG <= tokens. When DAG makespans are equal, prefer equal XG/XP to avoid
interval assembly, then fewer phone transfer frames and lower combined
phone compute and transfer service time. No history CSV is needed.
Manifest widths are placeholders in planner mode. Read requests.csv for
the executed widths and tried count.
The initial bank reload, calibration and planner time are excluded from
prefill_ms. Subsequent in-flight refills remain part of prefill. The separate
prefill_with_plan_ms includes online search. Compare predicted_ms against
prefill_ms, keeping in mind that per-region samples average over observed KV
positions and interpolate by width, with the smallest sample used for shorter
tails. The link model uses half the median RTT per direction and does not model
window backpressure or duplex contention. Context setup is not separately
modeled. There is no automatic placement or device memory prediction in
this mode. Check the GGUF architecture (llama or qwen3,
dense text only) and real device memory before scaling up.

Run `python tools/dual-llama/plan_smoke.py build/bin/llama-dual` for local
CPU loopback with reference logits on both architectures.
Run the deterministic ranking regression from the repo root:

```sh
c++ -std=c++17 tools/dual-llama/planner_ranking_test.cpp -o /tmp/dual-planner-ranking-test
/tmp/dual-planner-ranking-test
```

### Legacy tail coalescing (optional)

For a fixed-width diagnostic, set both endpoints to
`LLAMA_DUAL_CHUNK=256` and `LLAMA_DUAL_COALESCE_TAIL=1` before starting
`cycle-phone` / `cycle-pc`. Both peers use the adjusted width and log
`CYCLE_TAIL_COALESCE`. The fixed-mode protocol checks that both peers
enable this option.

For a calibrated sweep, add `--coalesce-tail` to the PC's
`run_all50.py pc --planner` command. Rebuild both endpoints: calibration
can now sample width 320, and the PC sends the actual adjusted XG/XP to
the phone in each request header. The DAG evaluates adjusted widths,
deduplicates equivalent pairs and retains independent XG/XP.
The CSV records both requested and runtime widths. Without this option,
the planner and historical replay retain their previous behavior.

The existing Region Ring rule merges a tail of at most one quarter of
the requested width by redistributing tokens over the full chunks:
771 at 256 becomes 257+257+257, and 1855 at 256 becomes seven chunks
of 265. Larger tails are unchanged.

### Ordinary mmap (PC, large dense models)

Add `--mmap` to `run_all50.py pc --planner`. The wrapper defaults to
`--resident 0` in this mode and rejects `--resident 1`. For the native
cycle commands set `LLAMA_DUAL_MMAP=1` and
`LLAMA_DUAL_RESIDENT_WEIGHTS=0` on the PC only. The phone keeps its
existing command and wire protocol.

Every GPU Region uses the ordinary llama.cpp GGUF mmap loader
(`use_direct_io=false`, `use_mlock=false`). The initial mapping
does not request whole-file prefetch for a split Region. Weights
are copied into the existing two GPU Banks when the Region is
loaded, with normal OS page caching; no dedicated disk-layer cache
or full CPU-resident copy is created. The live calibration measures
the same Region load, compute and link path used by subsequent
requests. The first two Bank loads remain outside the timed prefill;
in-flight reloads remain inside.

Check `CYCLE_WEIGHT_SOURCE mode=MMAP resident=0 mmap=1` and
`loading model tensors ... (mmap = true, direct_io = false)`
in the PC log. Do not expect `CYCLE_HOST_CACHE`. Without
`--mmap` the resident path uses the reusable Bank loader by default;
file-read remains unchanged.

For Llama 3.3 70B, both endpoints need the identical 80-layer GGUF,
a memory-fitting fixed G/P layout, and matching HTP support.
Use `--limit 1` first; restart the phone and choose a fresh output
directory for the full 50-prompt run. For example, the 80-block
layout `G5,P1` repeated 13 times followed by `G2` has 67 GPU and
13 phone layers; physical memory fit is not guaranteed. The fixed
layout DAG is not limited to the automatic placement search's five
cycles. Synthetic CPU regression commands:

```sh
python tools/dual-llama/plan_smoke.py build/bin/llama-dual --mmap
python tools/dual-llama/plan_smoke.py build/bin/llama-dual --mmap --70b-layout
```

## 32B Runtime ablations (dual-llama)

Rebuild both endpoints from the same revision. The default `full` mode
retains the previous scheduling, prefetch, bank reuse, layout and planner
behavior. The first three modes use two Banks and keep the same
resident weight source and reusable Bank loader as Full Cycle. Native
GPG is a separate no-Bank baseline.

| PC option | Physical layout | Chunk selection |
|---|---|---|
| `--runtime-ablation wo-async-prefetch` | Full Cycle | Replay Full Cycle actual XG/XP |
| `--runtime-ablation wo-drain-first` | Full Cycle | Replay Full Cycle actual XG/XP |
| `--runtime-ablation wo-multi-cycle` | `G8,G8,G8,G8,G8,P16,G8` | Fresh live DAG planning |
| `--runtime-ablation wo-gpu-weight-streaming` | `G40,P16,G8` (C39/G1/P16/G8 with prefix NGL=1) | Fresh native planning (or explicit replay) |

For the first two, use the **latest complete 50-row Full Cycle
requests.csv** for the same layout, not the bundled historical RPC
results or a partial rerun. Use `--history` instead of `--planner`;
the runner validates names, layout, status, actual chunk widths and
token count. Do not reapply tail coalescing to already-executed widths.
The modes do not change phone execution or the TCP protocol.

- `wo-async-prefetch`: after a Bank drains, release its owner as usual,
  but refill synchronously on the GPU worker only when a task in the
  new owner has its input ready and is selected. Initial two Bank
  loads, reuse, and Drain-First remain unchanged. Four
  `CYCLE_DEMAND_REFILL` records per 32B request are expected.
- `wo-drain-first`: choose the oldest dependency-ready GPU task whose
  Bank is available, using input completion and preceding KV commit
  as the readiness timestamp. Skip tasks blocked on Banks or data;
  retain asynchronous refill. `CYCLE_FIFO_CLAIM` logs each claim.
- `wo-multi-cycle`: logically G40/P16/G8, with the same six physical
  8-layer GPU windows and same GPU/phone layer counts as the recent
  32B Full Cycle. Adjacent GPU windows hand off FP32 activations
  locally, without phone traffic. The phone runs a single 16-layer
  Region. Two Banks, asynchronous refills and Drain-First stay on.
  The planner samples every physical window and the single phone
  Region, and uses the actual window topology. Its same-device
  edges are local rather than network transfers. Local activation
  materialization is still timed by the runtime.
  Use the explicit physical layout on **both endpoints**; a separate
  handshake variant verifies the device assignment of every window.

Example (PowerShell, PC only, from repo root):

```powershell
$Exe = ".\build-dual-cuda\bin\Release\llama-dual.exe"
$Model = "E:\llama\models\Qwen3-32B-Q4_K_M.gguf"
$Phone = "10.28.19.233"
$Full = "G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8"
$History = "PATH_TO_LATEST_FULL_CYCLE\requests.csv"
python tools/dual-llama/run_all50.py pc --exe $Exe --model $Model --ip $Phone --layout $Full --runtime-ablation wo-async-prefetch --history $History --out out\dual-32b-wo-async-prefetch
# Restart the phone with the same layout, then:
python tools/dual-llama/run_all50.py pc --exe $Exe --model $Model --ip $Phone --layout $Full --runtime-ablation wo-drain-first --history $History --out out\dual-32b-wo-drain-first
# Restart the phone with the single-cycle physical layout, then:
python tools/dual-llama/run_all50.py pc --exe $Exe --model $Model --ip $Phone --layout G8,G8,G8,G8,G8,P16,G8 --runtime-ablation wo-multi-cycle --planner --out out\dual-32b-wo-multi-cycle
```

Use the usual HTP environment, legacy mapping and WINDOW=16 on the
phone. For the first two modes the phone uses $Full's literal layout;
for the third, use:

```sh
./llama-dual cycle-phone-sweep "$HOME/models/Qwen3-32B-Q4_K_M.gguf" G8,G8,G8,G8,G8,P16,G8 0.0.0.0 50052 6 4
```

Native GPG (w/o GPU Weight Streaming) uses the normal llama model
allocation and native CPU/GPU scheduler, including operator offload.
The two PC models remain loaded across requests; each request recreates
its contexts without reloading weights. With CUDA, prefix NGL=1 and
an 8-layer GPU suffix, the 32B placement is C39/G1/P16/G8 (9 resident
GPU transformer blocks, 39 CPU blocks and 16 phone blocks). The output
head follows the existing dual-llama placement. No canonical host copy,
reusable weight Bank, weight uploader, or Bank refill is created.
Native operator offload can still transfer CPU-resident operands as
part of normal llama execution. This is a native GPG baseline, not an
isolated toggle of streaming within the multi-cycle layout.

Use `--planner --banks 0` for independent calibration and chunk
selection. Native GPG samples the exact three Regions and FP32 link;
the PC prefix and suffix share one worker. Its fixed-layout DAG scores
prefix drain, phone compute, both TCP directions, transaction credits,
and suffix dependencies without Bank loads. The first 50-prompt anchor
supplies calibration, and all samples reuse the same two PC models.
The native search permits a single chunk for short prompts. Calibration
is excluded from formal Prefill. If needed, replay is still supported
by replacing `--planner` with `--history $History --history-layout $Full`.
From the repo root:

```powershell
$History = "tools\dual-llama\results\20261221\qwen3-32b\requests.csv"
python tools/dual-llama/run_all50.py pc --exe $Exe --model $Model --ip $Phone --layout G40,P16,G8 --runtime-ablation wo-gpu-weight-streaming --native-prefix-ngl 1 --banks 0 --planner --out out\dual-32b-wo-gpu-weight-streaming-plan
```

Phone layout for this baseline (keep the usual HTP environment and
legacy mapping):

```sh
export LLAMA_DUAL_WINDOW=16
./llama-dual cycle-phone-sweep "$HOME/models/Qwen3-32B-Q4_K_M.gguf" G40,P16,G8 0.0.0.0 50052 6 4
```

Check `CYCLE_NATIVE_GPG` (cpu_layers=39 gpu_layers=9 phone_layers=16
banks=0), `CYCLE_NATIVE_PC_CONTEXT` (op_offload=1) and the two initial
`CYCLE_NATIVE_LOAD` records. No streaming `CYCLE_LOAD`, Bank allocation,
or Bank wait is expected. Start with `--limit 1` to verify the fixed
placement and memory budget on the real device.

Match the Full Cycle's tail-coalescing option when re-planning the
single-cycle layout. Check `CYCLE_RUNTIME_ABLATION` and
`runtime-ablation.json` to identify the mode, and for the streaming ablations ensure the original
resident/Bank-reuse log markers remain enabled. A new output directory
and freshly restarted phone are required for each run.
Try `--limit 1` first; the 16-layer phone Region must actually fit
on the device (including HTP session and context buffers). Do not
interpret an OOM as a throughput value.

### Fixed Cycle-count sweep

Use the Full runtime and live DAG planning, not the `wo-multi-cycle`
ablation. Each `P` region is one logical Cycle; adjacent `G` regions
are separate physical weight windows on PC. The existing local FP32
handoff, rank+2 rolling Bank refill and Drain-First policy are unchanged.
The DAG includes these local dependencies without charging TCP frames.

Candidate layouts (fixed GPU/Phone layer totals within each model):

| Cycles | 32B (48 G / 16 P) | 24B (30 G / 10 P) |
|---:|---|---|
| 2 | `G8,G8,P8,G8,G8,P8,G8,G8` | `G6,G6,P5,G6,P5,G6,G6` |
| 3 | `G8,G8,P5,G8,P6,G8,P5,G8,G8` | `G6,P3,G6,G6,P4,G6,P3,G6` |
| 4 | `G8,P4,G8,P4,G8,G8,P4,G8,P4,G8` | `G6,P2,G6,P3,G6,P3,G6,P2,G6` |
| 5 | `G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8` | `G5,P2,G5,P2,G5,P2,G5,P2,G5,P2,G5` |
| 6 | `G7,P3,G7,P2,G7,P3,G7,P3,G7,P2,G7,P3,G6` | `G5,P2,G4,P1,G4,P2,G4,P2,G4,P1,G4,P2,G5` |

For each layout, restart the phone with the identical layout and
recalibrate on the PC (`--runtime-ablation full --planner`). Do not
reuse a different layout's recorded profile. Keep the two Banks, weight
source, tail setting, HTP configuration, prompt set and network
conditions consistent. First use `--limit 1` to check memory and
connectivity, then `--limit 50` with a fresh output directory. Check
`CYCLE_RUNTIME_ABLATION` for the expected Cycle and GPU window counts.
The layouts are candidates, not hardware-validated memory guarantees.

### Resume an interrupted ShareGPT sweep

Restart the phone process with the same layout/settings. On the PC, repeat
the original `run_all50.py pc` command with the same `--out` directory and
add `--resume`. No C++ rebuild is necessary.

- The wrapper checks the job order and reads complete PASS records in
  `requests.jsonl`. It skips those requests, repairs the CSV if it was
  interrupted mid-write, and continues with the original global indices.
  An incomplete final JSONL line is deliberately rerun.
- The original `pc.log`, profile and manifest are preserved. Each restart
  stores its own logs, samples and manifest under `resume-001`,
  `resume-002`, etc. The root `requests.csv` and `requests.jsonl` contain
  the combined results, and `summary.csv` is regenerated on completion.
- Full adaptive planning replays the original complete calibration for
  selection after a restart; the C++ runtime still performs live warmup.
  Explicit recorded profile arguments must be kept unchanged. Historical
  chunk replay can also resume. Live native-GPG and live `wo-multi-cycle`
  continuation after a completed request is not supported because the
  binary does not accept recorded calibration replay in those modes.
- Keep the model, executable, prompt contents, placement, settings and
  network/device conditions the same. New runs save a config snapshot;
  older runs without it receive a warning and are checked against their
  saved job plan, prompt copies and available log markers. The wrapper
  cannot establish that the phone hardware or network stayed unchanged.
- `--limit` is the final total, not the count of additional prompts.
  It may be increased, but not reduced below the original requested limit.
  If all requested records already exist, no PC process is started.

Run the Python-only mocked subprocess regression:

```sh
python tools/dual-llama/test_run_all50_resume.py
```

### Planner ablation: w/o DAG

Use `--planner --planner-ablation wo-dag` on the PC. This is a
planner-only ablation, based on the historical linear no-DAG score.
It retains the Full Cycle placement, live calibration, candidate grid,
ranking, tail-coalescing setting and runtime (including asynchronous
refill, Bank reuse and Drain-First). It replaces the DAG makespan with
the sum of per-Region compute service, link service and rolling weight
refills. For a chunk width X and N tokens, service is scaled by N/X;
both TCP directions use XP-sized frames. The first two preloaded Banks
are excluded, and the remaining refills are counted without overlap.
No queueing, overlap or per-tail event simulation is performed in the
score. Actual execution still uses the normal Full Cycle scheduler.

Run the phone exactly as for Full Cycle with the same layout and port.
Only the PC binary needs rebuilding; the wire protocol is unchanged.

```powershell
python tools/dual-llama/run_all50.py pc --exe $Exe --model $Model --ip $Phone --layout $Full --planner --planner-ablation wo-dag --out out\dual-32b-wo-dag
```

The output must report `CYCLE_RUNTIME_ABLATION mode=full` and
`CYCLE_PLANNER_ABLATION mode=wo-dag scoring=LINEAR_SUM_NO_QUEUE event_simulation=0`.
The live samples, per-request prediction, chosen widths and planning
time are saved as usual, along with `planner-ablation.json`. Omit
`--planner-ablation` to retain the original DAG mode. Match the
Full Cycle's tail-coalescing option and other runtime settings.

CPU loopback correctness and selected policy regressions:

```sh
build/bin/test-region-ring-planner --dual-fixed-cycle-counts
python tools/dual-llama/sweep_smoke.py build/bin/llama-dual --quick --runtime-ablations
python tools/dual-llama/plan_smoke.py build/bin/llama-dual --single-cycle
python tools/dual-llama/plan_smoke.py build/bin/llama-dual --mixed-cycle
python tools/dual-llama/sweep_smoke.py build/bin/llama-dual --quick --mixed-cycle
python tools/dual-llama/plan_smoke.py build/bin/llama-dual --native-gpg
python tools/dual-llama/plan_smoke.py build/bin/llama-dual --wo-dag
```

## Static PC Decode after CYCle Prefill (experimental)

This opt-in sweep keeps the final two prepared GPU Bank leases and their KV
contexts. Earlier PC Regions export only sequence 0 KV before their Bank is
reused. The missing phone weights are mapped from the local GGUF once on PC
and warmed with batch 1 (use `--decode-no-mmap` to read them at startup).
After the activation stream drains, the phone sends sequence state for each
Region, PC imports it into CPU Region contexts with identical layer bounds,
and each subsequent token runs through the local Region chain using ordinary
`llama_decode`. The last two GPU Regions retain weights and KV in place.
There is no phone computation or Bank refill during Decode. The CPU contexts
are reused; at the next request two initial Bank refills restore the Prefill
placement.

First version: only Full runtime with two prepared CPU-resident Banks,
final PC Region, dense Qwen3/Llama, one sequence, context capacity 2048.
It is not a single fused native full-model graph. PC KV export cost is
charged to prefill. In synchronous mode the phone exports and sends KV
after its activation stream drains. In asynchronous mode it exports each
completed phone Region in a background worker, using a second TCP connection
(port+1) and the same phone writer. The writer prioritizes queued activation
responses over KV fragments. The PC receives KV in the background but does
not import CPU contexts until after Prefill. Only exposed wait and import
time are charged to the transition. Missing weights are prepared at process startup.
The first token comes from Prefill, and `--decode-tokens 32` requests up to
32 **additional** token forwards (greedy, stops at EOG). The script reports
actual completed steps, not the requested count. Both peers must be rebuilt
and must agree on the decode token limit. No setting is changed for ordinary
Prefill-only runs.

Phone (reuse the working Hexagon library environment):

```sh
export LLAMA_DUAL_DECODE_TOKENS=32
export LLAMA_DUAL_WINDOW=16
export LLAMA_DUAL_COALESCE_TAIL=0
export LLAMA_DUAL_HTP_MAPPING=legacy
./llama-dual cycle-phone-sweep ~/models/Qwen3-32B-Q4_K_M.gguf G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8 0.0.0.0 50052 6 4 2>&1 | tee phone-static-decode.log
```

PC (PowerShell, from the repository):

```powershell
python .\tools\dual-llama\run_decode.py `
    --exe .\build-dual-cuda\bin\Release\llama-dual.exe `
    --model E:\llama\models\Qwen3-32B-Q4_K_M.gguf `
    --prompts E:\llama\datasets\sharegpt\sharegpt50_short `
    --ip 10.28.19.233 --port 50052 --chunk 256 --decode-tokens 32 `
    --out out\dual-32b-static-decode
```

Default: the ten `prompt_1024_*.txt` files; for all prompts use
`--pattern 'prompt_*.txt' --limit 50`. Change XG/XP with `--xg` and `--xp`,
or use `--planner` to calibrate and plan chunks. Context length must fit the
prompt plus requested decode steps. For a tiny CPU-only correctness test
use `decode_smoke.py` below, which checks logits against an unsplit CPU model
over Prefill and Decode and checks repeated requests. Do not use the full
32B model with `--check` (it allocates an additional reference model).

One full warmup request is excluded from the formal statistics by default
(`--warmup 0` disables it). For asynchronous KV return, rebuild both peers,
set `LLAMA_DUAL_KV_OVERLAP=1` and `LLAMA_DUAL_KV_FRAGMENT_KIB=256` on the phone,
and add `--kv-mode async --kv-fragment-kib 256` to the PC command. Make sure
port+1 (50053 in the example) is available. Both peers must agree on the mode
and fragment size. For the synchronous baseline, set
`LLAMA_DUAL_KV_OVERLAP=0` on the phone and use `--kv-mode sync` (default) on
the PC. Calibration and ordinary prefill-only requests do not transfer KV.
The priority is application-level: TCP buffering and the shared physical
link may still cause contention. Measure Prefill plus transition latency.

`requests.csv` contains Prefill throughput (with PC KV export),
`pc_export_ms`, `switch_ms`, KV bytes, `first_step_ms`,
`first_decode_gap_ms`, and Decode time/throughput. The gap measures the
wall time from Prefill completion to the first Decode forward's completion.
`kv_wait_ms` measures exposed KV receive waiting, `kv_import_ms` measures
CPU context restores, and `kv_overlap_ratio` counts completed phone KV
payload fragments received by Prefill end. `decode_tps` is the pure
per-forward rate; `effective_decode_tps` includes the exposed switch and
inter-forward wall time, and is the preferred rate for end-to-end comparison.
The
`CYCLE_DECODE_LAYOUT` and `CYCLE_LOAD` records establish placement and
absence of refill during Decode. For ordinary Prefill runs on the phone,
unset `LLAMA_DUAL_DECODE_TOKENS` before restarting.

Run the CPU correctness smoke test after building `llama-dual`:

```sh
python tools/dual-llama/decode_smoke.py build/bin/llama-dual
```
