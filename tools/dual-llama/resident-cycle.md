# Resident PC/Phone layout experiment

This experimental mode compares layer ordering, not the Full CYCle runtime.
Rebuild `llama-dual` on both endpoints. The terminal Phone region sends
raw hidden rows back to a CPU-only RMSNorm/LM head (zero transformer layers).
All PC regions use ordinary, persistent model buffers. NGL allocates the last
specified number of transformer blocks **within each local PC region** to CUDA.
The remaining blocks use CPU with the normal CUDA operator-offload policy.
The output head is CPU-only in every configuration. Native operator offload can
still transfer weights; the experiment disables custom Bank streaming only.

## Sanity check before a device run

```powershell
python tools/dual-llama/resident_cycle_smoke.py .\build-dual-cuda\bin\Release\llama-dual.exe
python -m unittest discover -s tools/dual-llama -p test_resident_cycle.py
```

The smoke check uses tiny CPU GGUF models (Qwen3 and Llama), checks 1/2/4
terminal-Phone layouts against unsplit logits, checks request reset and verifies
no custom weight Bank was allocated. It requires a rebuilt executable.

## Profile

The driver fixes GPU=16, and supports Phone=16,20,24 and the remaining CPU
layers. Run each candidate independently, with one warmup and three measured
requests per chunk (128, 256) on the same `prompt_1024_05.txt`.

Print the matching phone command on the PC:

```powershell
python tools/dual-llama/run_resident_cycle.py phone --phone-layers 24
```

Execute that command in the phone's existing llama-dual / HTP library directory,
wait for DUAL_READY, then on PC:

```powershell
python tools/dual-llama/run_resident_cycle.py pc --phone-layers 24 --ip 10.28.19.233 --out out/resident-profile-p24
```

Repeat with phone layers 16 and 20, changing the output directories. Both runs
must use the same layout and port. If the model does not fit, retain the log and
do not count the failure as a completed sweep. The phone's four HTP sessions
share physical RAM; this mode uses globally balanced round-robin HTP assignment
so that changing region boundaries does not change the number of resident
layers per session. Existing legacy/rpc policies are unchanged.

Copy the matching phone log to the PC and run:

```powershell
python tools/dual-llama/run_resident_cycle.py analyze --out out/resident-profile-p24 --phone-log phone-p24-c1.log
```

The analyzer checks actual resident CUDA/HTP layers, all request completions,
chunk coverage, and all cross-device transactions. `summary.csv` reports
the mean full-chunk PC transformer and Phone compute times, excluding each
request's first and partial-tail chunks; head compute is separately reported.
Warmups are excluded from summary averages. The three ratios are preliminary
load measurements and do not select the formal layout automatically.

## Formal experiment

Once the same allocation is selected for all groups, run both ends with
`--cycles 1`, `--cycles 2`, and `--cycles 4`, and PC `--phase formal`:

```powershell
python tools/dual-llama/run_resident_cycle.py phone --phone-layers 24 --cycles 4
python tools/dual-llama/run_resident_cycle.py pc --phone-layers 24 --cycles 4 --phase formal --out out/resident-p24-c4
```

The script uses the same 10 prompt_1024 files at both fixed chunk sizes, plus
excluded warmups. End-to-end latency includes request headers and phone setup,
PC graph preparation, communication, compute and the CPU head, but not initial
model loading. Each group uses the same FIFO ready-task scheduler, no Planner,
no tail merge, no custom Bank allocation or prefetch. `G` in the wire layout
means a mixed PC region in this mode; `LLAMA_DUAL_RESIDENT_NGL` determines the
resident CUDA count in each such region, including a final 0 for the CPU head.

`timeline.csv` records compute, sends and receive-payload intervals (not the
blocking receive-before-header interval). Cross-device time alignment is
estimated from causal constraints on matching packet headers, never by
subtracting raw clocks. The uncertainty column is half the feasible offset
range; if it is inconsistent, cross-clock overlap fields remain blank. PC and
Phone compute idle times are request wall time minus local compute time
(including setup/wait/communication, not necessarily device power idle).
Communication/compute overlap is the observed socket-service interval overlap
with the union of device compute, not precise physical wire utilization.


## Uneven resident layouts

The runtime already supports unequal G/P regions. The driver accepts both
`--layout` and `--ngl` on the PC and phone-command modes. G denotes all
local PC layers; each NGL entry is the resident CUDA count for that G region.
The remainder is CPU. The zero-layer CPU LM head is appended automatically.

For example, shorten the first of four cycles while keeping GPU=16, CPU=24,
Phone=24, and the same fixed chunks:

```powershell
python tools/dual-llama/run_resident_cycle.py phone --phone-layers 24 --cycles 4 --layout G8,P4,G10,P6,G10,P6,G12,P8 --ngl 3 4 4 5
python tools/dual-llama/run_resident_cycle.py pc --phone-layers 24 --cycles 4 --layout G8,P4,G10,P6,G10,P6,G12,P8 --ngl 3 4 4 5 --phase formal --out out/resident-p24-c4-uneven
```

Use the same layout on both endpoints and a fresh output directory. The
analyzer checks actual GPU/HTP layer indices from the explicit regions.
No runtime rebuild is needed for this driver-only change.
