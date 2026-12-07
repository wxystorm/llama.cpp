# Region Ring: bounded disk-to-RAM layer cache (experimental V1)

This is a runtime-only extension of the existing GPU weight-streaming path.
The Planner, Region/Chunk ordering, GPU Bank capacities, Drain-First, and
Phone execution are unchanged. GPU Bank READY still means every required
weight upload completed. No pinned staging is used in disk-cache mode.

## Configuration

- `LLAMA_REGION_RING_PC_DISK_STREAM=auto` (default): enable when canonical PC
  GPU+reserved CPU/global weights exceed the usable RAM weight budget.
- `LLAMA_REGION_RING_PC_DISK_STREAM=0`: disable, keep the old path.
- `LLAMA_REGION_RING_PC_DISK_STREAM=1`: force for controlled experiments.
- `LLAMA_REGION_RING_PC_RAM_BUDGET_MIB` (optional): cap the total PC weight RAM
  budget. Available RAM minus 2048 MiB is the default cap; CPU layers and
  global weights are deducted before allocating GPU layer slots.
  This controls the explicit cache, not the OS file page cache or peak RSS.

Use the existing fixed layout route (apply-wide, SKIP_PROFILE=1,
FORCE_LAYOUT, FORCE_XC/XG/XP) and `--fit off` to avoid automatic sizing.
The automatic Planner is not extended to search over disk-backed layouts.
Use buffered I/O; do not use mlock, direct I/O or check-tensors in this mode.
Disk streaming switches to mmap even when the original command used no-mmap,
and disables the old whole-GGUF prefetch and optional RAM_PRELOAD.

## Execution

The canonical ggml tensor metadata and mmap addresses remain stable.
File offsets are captured from GGUF metadata and the original file handles
are retained by the model. A background reader fills bounded, ordinary
pageable slots with the tensors of one layer. At initialization the first
two GPU regions are uploaded via those slots; the producer fills remaining
slots for the not-yet-resident layers before the first request. Already
consumed layers are not speculatively reread until a later Bank restore
starts a new traversal. The upload helper groups independent
immutable copies across graph splits by layer, and keeps the source slot
alive until the event recorded after the last copy in the layer completes.
A separate event reaper releases the slot and wakes the disk producer.
The consumer prioritizes a missing requested layer; only an unconsumed READY
slot may be replaced on demand. COPYING/INFLIGHT/READING slots cannot be
overwritten. All per-region upload completion and GPU Bank synchronization
remain intact.

CPU-resident regions and non-layer tensors are not streamed by this cache.
This V1 targets the normal full-region two-Bank Prefill path, with a single
active context. Tiny/decode and other legacy demand paths keep their
canonical mmap source. Host operator offload, automatic disk-aware
planning, and Phone Llama architecture changes are not part of this patch. Buffered file reads can hit
the OS page cache; READ_DONE time is not proof of physical SSD I/O.

## Validation

Build llama-server and use a known-correct Qwen3 fixed layout first.
A/B disk_stream=0 vs disk_stream=1 with a small RAM budget (large enough for
reserved CPU/global weights plus at least one GPU layer). Compare logits/
output with the original run; verify no stale data on a second request.
Log `[REGION_RING_DISK_CACHE]` CONFIG, INIT, READ_START, READ_DONE,
ACQUIRE, H2D_SUBMITTED, SOURCE_RELEASE, INITIAL_READY and existing
BANK_MOVER REFILL_DONE. READ_START/READ_DONE and release/submission
records contain ggml monotonic timestamps for overlap checks.
Within one G-region refill, SOURCE_RELEASE for an earlier layer should
precede completion of later layers; READ_DONE/ACQUIRE expose stalls.
Actual H2D bandwidth, GPU compute overlap, RSS, physical SSD reads, and
the 70B end-to-end path still require hardware testing.
