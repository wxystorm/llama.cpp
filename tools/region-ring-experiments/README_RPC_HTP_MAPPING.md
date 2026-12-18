# RPC HTP mapping A/B

Rebuild both the PC and phone from the same commit. Keep the existing
plan-controlled HTP-only phone startup, four FastRPC sessions, locked
layout, historical chunk replay, aligned prefill timing and prompt sequence.

Set only this additional environment variable on the PC (PowerShell):

```powershell
$env:LLAMA_REGION_RING_HTP_MAPPING = "dual_legacy"
```

The PC sends the selected mapping in the reserved early-weight reset
descriptor. The phone does not need a new environment variable. A phone
without this mode rejects the non-default reset rather than silently
using striped placement. Unset the PC variable (or use `striped`) to
restore the original mapping.

For G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7 the expected mapping is:

| Phone layers | Original RPC | dual_legacy |
|---|---|---|
| 7..10 | 0,1,2,3 | 0,1,2,3 |
| 18..21 | 1,2,3,0 | 0,1,2,3 |
| 30..34 | 2,3,0,1,2 | 0,0,1,2,3 |
| 42..45 | 3,0,1,2 | 1,2,3,0 |
| 53..56 | 0,1,2,3 | 1,2,3,0 |
| Total by HTP0..3 | 5,5,6,5 | 6,5,5,5 |

Check `[PHONE_NPU_PLAN] event=RESET ... mapping=dual_legacy status=PASS`
and each `[PHONE_NPU_EARLY_WEIGHTS] event=LAYER ... session=... backend=HTP...`
record. Graphless chains should log `session_policy=DUAL_LEGACY`.
The existing region/Chunk execution, graph building and compute backend
logic are retained. The PC memory estimate uses the same mapping.

The standalone `test-phone-htp-placement` test checks both mappings,
per-session weight estimates and lock coverage for the five-layer P
region without model or hardware dependencies.
