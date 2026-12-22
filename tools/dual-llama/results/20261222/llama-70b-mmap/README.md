# Llama 3.3 70B Q4_K_M - dual-llama ShareGPT50 (2026-12-22)

- Ordinary PC mmap; custom disk-layer cache and CPU resident weights disabled.
- Layout: (G5,P1) x 13, G2 (67 GPU, 13 phone layers), two GPU banks, online fixed-layout planner.
- Completed 50/50 prompts. Mean prefill: 13.139 tok/s; weighted: 13.600 tok/s; weighted with online plan: 13.598 tok/s.
- Mean online planner: 4.983 ms. One-time calibration: 257742.480 ms (not included in prefill).
- Raw requests, calibration samples and summary retained.
