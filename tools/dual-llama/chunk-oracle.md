# Offline integer Chunk Oracle (Full G/P Cycle)

This is an opt-in CPU-only experiment for a **fixed alternating G,P,...,G layout**, the current 22-point adaptive profile and Full two-bank predictor. It does not run inference, contact the phone or change any online Planner, runtime, protocol, layout or default flags. Every number is a modeled Prefill makespan, not a hardware timing. The current predictor ignores the live transaction-credit window and some host assembly overhead; this oracle deliberately preserves its semantics.

## Build

PowerShell, using the existing build directory:

```powershell
git pull origin feat/dual-llama-phone-cpu-20261215
cmake --build build-dual-cuda --config Release --target llama-dual-chunk-oracle
```

The target is excluded from the default build. On Linux it can be built with either CMake or a CPU-only compiler directly:

```bash
c++ -std=c++17 -O2 -pthread tools/dual-llama/chunk-oracle.cpp -o /tmp/llama-dual-chunk-oracle
```

## Replay a real fixed-layout calibration

Use the original **complete 22-point profile.jsonl** or the first run's locked resume-calibration.jsonl. The usual run_all50.py Full adaptive invocation writes the live profile automatically; --profile-jsonl on run_all50.py is for replay, not capture. If the original run is available, no additional GPU/phone calibration is necessary.

Example for 32B, five Cycle, 11 Regions:

```powershell
python .\tools\dual-llama\run_chunk_oracle.py `
    --exe .\build-dual-cuda\bin\Release\llama-dual-chunk-oracle.exe `
    --profile-jsonl .\out\dual-32b-adaptive-chunks\profile.jsonl `
    --layout G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8 `
    --hidden 5120 --lengths 66 460 984 1855 `
    --out .\out\32b-chunk-oracle --grid --heatmap
```

Use a new output directory. The optional --heatmap switch requires Python NumPy and matplotlib, otherwise omit it; --grid gives the numerical grid. A full matrix of exact predicted makespans is available with --exhaustive --heatmap. Without --exhaustive, gray/empty heatmap cells are **not simulated**, not interpolated results. The other heatmap separately shows conservative lower bounds.

If the entire console sweep log contains both CYCLE_SELECT and the [i/50] summary lines, use --requests-log instead of --lengths:

```powershell
python .\tools\dual-llama\run_chunk_oracle.py `
    --exe .\build-dual-cuda\bin\Release\llama-dual-chunk-oracle.exe `
    --profile-jsonl .\out\dual-32b-adaptive-chunks\profile.jsonl `
    --layout G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8 `
    --hidden 5120 --requests-log .\out\adaptive-console.txt `
    --out .\out\32b-oracle-all50
```

The driver scores unique N once and expands the results back to each request. It checks width/count/time against the original mixed results. If a historical width and the offline winner have the same logged predicted time but differ in width, an independent unpruned audit confirms that both are actual mixed candidates with matching full modeled makespans.

If the calibration does not exist yet, run only the first/longest prompt with the same Full adaptive options as the original experiment (e.g. --planner --adaptive-chunks --runtime-ablation full --banks 2 --resident 1 --window 16 --limit 1 and a new --out directory). Do not supply an old sparse profile or switch model, layout, hardware, memory mode or network while comparing. Upload that output directory's profile.jsonl. Multiple concatenated/resumed calibrations are rejected; use the locked first calibration instead. The raw profile does not itself identify the model or layer allocation; keep its originating run-config.json.

## Method and exactness scope

Three search scopes share exactly one profile, layout and current Full event simulator:

1. **adaptive_mixed:** call the existing cycle_profile::choose(... adaptive_chunks=true) unchanged.
2. **integer_homogeneous:** every legal integer pair with XG=XP.
3. **integer_heterogeneous:** every legal integer XG × XP, which includes homogeneous pairs.

The integer domain is the closure of all widths 16..min(profile maximum, floor(N/2) on GPU or N on Phone) under the existing small-tail coalescing rule. This includes effective widths such as ceil(N/2) for odd N, which may exceed the initial GPU cap by one. Every mixed width is checked to belong to the domain. All actual tails use N-(m-1)X. No synthetic k/width extrapolation outside the supplied 22-point profile.

A fast bound precomputes exact Region work, directional XP-sized physical frame work, refill work, first-GPU prefix and final-GPU suffix. For a serial resource, mandatory head H + work W + mandatory tail Q bounds the makespan. Two same-Bank replacement chains independently provide bounds (max, never their sum). The next level is the existing dual_bounds mandatory DAG/resource bound. Neither the historical affine balance estimate nor the number of logical G/P interval intersections prunes a candidate.

Candidate ordering is by fast lower bound; the current mixed and homogeneous winners seed a feasible incumbent. Only strict bound>incumbent with a numerical margin prunes. --exhaustive simulates all pairs without either prune and verifies fast bound <= mandatory DAG bound <= makespan. Unrelated simulator failures are errors, not silently discarded candidates. Current production physical transfers are C*ceil(N/XP) frames in each direction, each direction C*N*hidden*sizeof(float) payload bytes. Both checks run for each exact simulation.

--budget K optionally limits new scorer calls per integer policy (not mixed seeding). If a budget stops the search, the output preserves the incumbent U and the minimum remaining conservative lower bound L; the same-profile/model optimum is in [L,U]. The worst possible relative predicted regret is U/L-1. A closed bound search has certificate gap zero. This is not a guarantee of true hardware latency, especially under network drift, host copies, and unsimulated transaction credits.

Outputs:
- summary.csv: policies, predicted_ms, integer domain and tails, measured CPU search time, pruning counts, certificate gap, physical frames/bytes and predicted regret interval relative to the full integer scope.
- requests_compare.csv / requests_summary.json: when --requests-log is provided, expanded per-request results, predicted savings, original mixed planning time and cloud search timings. Repeated lengths are weighted by request count.
- grid.csv: candidate status and lower/full predicted values (only when simulated).
- manifest.txt, profile.jsonl, metadata.json: exact source profile hash, input and scorer identity for reproduction.
- heatmap_N*.png: lower bound and exact simulation panels; use --exhaustive for complete exact predicted landscapes.

Timing: mixed search_ms measures the existing choose; integer search_ms includes its search and shared precompute; cumulative_ms for the full oracle is measured from before precompute through the preceding mixed/homogeneous incumbent and exact-score parity check. Cloud CPU times are not PC/phone times. Planner overhead is not part of the predicted Prefill makespan; compare it separately before proposing an online policy.

## Regression and synthetic use

```bash
c++ -std=c++17 -O2 -pthread tools/dual-llama/layout-plan.cpp -o /tmp/llama-dual-layout-plan
python tools/dual-llama/test_chunk_oracle.py /tmp/llama-dual-chunk-oracle /tmp/llama-dual-layout-plan
python tools/dual-llama/run_chunk_oracle.py --exe /tmp/llama-dual-chunk-oracle --synthetic --out /tmp/chunk-oracle-synthetic --grid
```

The tests cover small odd/short N, full integer domain, exact tails, asymmetric hardware costs, physically correct frame counts/bytes, exhaustive versus both bound-pruning layers, budget certificates, parity with the existing offline layout scorer, and rejection of incomplete profiles. The synthetic mode is explicitly marked; invented costs are not research measurements.

No changes to current online behavior are implied by a favorable oracle result. Evaluate promising selected widths in matched real hardware experiments before adopting a new strategy.
