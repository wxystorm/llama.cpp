"""Check dynamic chunk generation and opt-in replay using the CPU scorer."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from chunk_policy import ADAPTIVE_WIDTHS, adaptive_widths
from run_all50 import prepare_profile_replay
from run_layout_plan import chunk_work


def check(exe, root):
    # Synthetic discontinuity after 128, similar to the measured GPU curve.
    widths = ADAPTIVE_WIDTHS
    samples = [(w, 4 + .16*w + (7 if 128 < w <= 160 else 0)) for w in widths]
    generated = adaptive_widths(1568, samples, True)
    assert 128 in generated and 131 in generated
    assert chunk_work(samples, 1568, 128) < chunk_work(samples, 1568, 131)
    assert adaptive_widths(32, samples, True) == [16]
    assert 1 not in generated and 8 not in generated
    # Dynamic search strictly contains legacy raw and coalesced candidates.
    layout = "G4,P4,G4"
    lengths = (32, 93, 1568)
    records = [layout, "1 1"]
    profile = []
    for w, t in samples:
        service = [t, 1 + .18*w, t]
        records.append(" ".join(map(str, [w, 1+w*.04, *service])))
        for r, ms in enumerate(service):
            profile.append(dict(region=r, width=w, compute_ms=ms,
                                link_ms=1+w*.04, refill_ms=0 if r == 1 else 1))
    profile.append(dict(samples=len(widths), elapsed_ms=1000))
    raw = root/"profile.jsonl"
    raw.write_text("".join(json.dumps(x)+"\n" for x in profile))
    a = SimpleNamespace(layout=layout, coalesce_tail=False, adaptive_chunks=True,
                        profile_jsonl=raw, profile_short_jsonl=None)
    replay, ids = prepare_profile_replay(a, [{"prompt":"prompt_1024_10.txt"}], root)
    assert ids == [0] and replay.read_text().splitlines()[1] == str(len(widths))
    a.adaptive_chunks = False
    try:
        prepare_profile_replay(a, [{"prompt":"prompt_1024_10.txt"}], root)
    except ValueError:
        pass
    else:
        raise AssertionError("Dense calibration accepted as legacy")
    data = root/"manifest.txt"
    def run(policy, mode):
        data.write_text("\n".join(["DUAL_LAYOUT_PLAN_V1", f"12 5120 {policy} 1 {len(widths)} {len(lengths)}",
                                  " ".join(map(str,lengths)), *records]))
        return list(csv.DictReader(subprocess.check_output([exe, str(data), mode], text=True).splitlines()))
    full = run(2, "--exhaustive")
    pruned = run(2, "--bound")
    for legacy in (0, 1):
        for new, old in zip(full, run(legacy, "--exhaustive")):
            assert new["tokens"] == old["tokens"]
            assert float(new["predicted_ms"]) <= float(old["predicted_ms"]) + 1e-8
    assert all(a["predicted_ms"] == b["predicted_ms"] for a, b in zip(full, pruned))
    for r in full:
        n = int(r["tokens"])
        assert int(r["xg"]) in adaptive_widths(n, samples, True)
        assert int(r["xp"]) in adaptive_widths(n, [(w, 1+.18*w) for w in widths], False)
    print("adaptive chunks and profile replay: PASS")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1], Path(tmp))
