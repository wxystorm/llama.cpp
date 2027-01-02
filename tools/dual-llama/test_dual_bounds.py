"""Run with python test_dual_bounds.py PATH_TO_LAYOUT_PLAN."""
import csv
import random
import subprocess
import sys
import tempfile
from pathlib import Path


def check(exe, root, merge):
    rng = random.Random(37)
    lengths = [32, 73, 193, 271, 513]
    widths = [16, 32, 64, 96, 128, 256]
    records = []
    for k in range(1, 6):
        for i in range(5):
            depths = [32 - 2*k - i, 1+i] + [1]*(2*k-1)
            records.append(",".join(("GP"[j % 2] + str(d)) for j, d in enumerate(depths)))
            records.append(" ".join(str(rng.uniform(1, 100)) for _ in range(k+1)))
            speeds = [rng.uniform(.01, .4) * (5 if i == 4 else 1) for _ in depths]
            for w in widths:
                costs = [1+w*v*rng.uniform(.85, 1.15) for v in speeds]
                records.append(" ".join(map(str, [w, .4+w*.04, *costs])))
    manifest = root / "cases.txt"
    manifest.write_text("\n".join(["DUAL_LAYOUT_PLAN_V1", f"32 5120 {merge} 25 6 5",
                                   " ".join(map(str, lengths)), *records]))

    def run(mode):
        output = subprocess.check_output([exe, str(manifest), mode], text=True)
        return list(csv.DictReader(output.splitlines()))

    full = run("--exhaustive")
    bounded = run("--bound")
    assert len(full) == 125
    reference = {}
    totals = {}
    for r in full:
        spec = r["layout"]
        t = float(r["predicted_ms"])
        lb = float(r["pipeline_lb_ms"])
        assert max(float(r["dependency_lb_ms"]), float(r["resource_lb_ms"])) <= lb + 1e-6
        assert lb <= t + 1e-6 and t <= float(r["serial_ms"]) + 1e-6
        for lane in ("phone", "weight"):
            overlap = float(r[f"gpu_{lane}_overlap_ms"])
            assert 0 <= overlap <= min(float(r[f"{x}_busy_ms"]) for x in ("gpu", lane)) + 1e-6
        assert float(r["pipeline_fill_ms"]) + float(r["phone_busy_ms"]) + float(r["pipeline_drain_ms"]) <= t + 1e-6
        assert r["pruned"] == "0"
        reference[spec, r["tokens"]] = r
        totals[spec] = totals.get(spec, 0) + t
    skipped = set()
    for r in bounded:
        spec = r["layout"]
        if r["layout_bound_ms"]:
            skipped.add(spec)
            assert float(r["layout_bound_ms"]) * len(lengths) <= totals[spec] + 1e-6
        else:
            orig = reference[spec, r["tokens"]]
            assert all(r[key] == orig[key] for key in orig if key != "pruned")
    for k in range(1, 6):
        assert min((v, s) for s, v in totals.items() if s.count("P") == k)[1] not in skipped
    assert skipped and any(int(r["pruned"]) for r in bounded if r["tokens"])
    assert any(int(r["drain_overrides"]) for r in full)
    print("merge", merge, "layouts skipped", len(skipped), "overrides", sum(int(r["drain_overrides"]) for r in full))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for merge in (0, 1, 2):
            check(sys.argv[1], Path(tmp), merge)
