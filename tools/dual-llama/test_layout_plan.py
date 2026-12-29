"""CPU-only synthetic profile and end-to-end layout search regression."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from run_layout_plan import WIDTHS, parse_layout, read_profile, session_loads

HERE = Path(__file__).resolve().parent
LAYOUTS = ("G8,P1,G6,P2,G8,P5,G6,P12,G8,G8", "G8,G8,G8,G8,G8,P16,G8")


def synthetic(directory, layout):
    directory.mkdir()
    config = dict(layout=layout, model={"path":"synthetic"}, exe={"path":"synthetic"},
                  threads=8, planner=True, runtime_ablation="full", planner_ablation="full",
                  backend="cuda", banks=2, resident=1, mmap=False, bank_reuse="1", window=16,
                  coalesce_tail=False, ip="127.0.0.1", port=50052, profiles=[])
    (directory / "run-config.json").write_text(json.dumps({"config":config}), encoding="utf-8")
    (directory / "requests.jsonl").write_text(json.dumps(dict(
        index=1, prompt="prompt_1024_10.txt", status="PASS",
        runtime_layout=layout, prefill_ms=2000))+"\n", encoding="utf-8")
    rows = []
    for w in WIDTHS:
        for i, (d, n) in enumerate(parse_layout(layout)):
            rows.append(dict(region=i, width=w, chunks=4,
                             compute_ms=n*(1+w/40)*(1 if d == "G" else 2),
                             link_ms=1+w/3, refill_ms=15*n if d == "G" else 0))
    rows.append(dict(samples=len(WIDTHS), elapsed_ms=1000))
    (directory / "profile.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")


def main():
    exe = Path(sys.argv[1]).resolve()
    assert session_loads(parse_layout(LAYOUTS[1]), 4, "legacy") == [4,4,4,4]
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        for i, layout in enumerate(LAYOUTS):
            synthetic(root / str(i), layout)
        out = root / "out"
        subprocess.run([sys.executable, str(HERE / "run_layout_plan.py"), "--exe", str(exe),
                        "--profile-dirs", str(root/"0"), str(root/"1"), "--out", str(out),
                        "--bandwidth-mbps", "300", "--phone-min", "12", "--phone-max", "16",
                        "--cycles-max", "6", "--extra-windows", "0", "--lengths", "96", "512"], check=True)
        with (out / "layout-ranking.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len({int(r["phone_layers"]) for r in rows}) > 1
        assert {int(r["cycles"]) for r in rows} == set(range(1, 7))
        for r in rows:
            regions = parse_layout(r["layout"])
            assert sum(n for _, n in regions) == 64
            assert max(n for d, n in regions if d == "G") <= 8
            assert int(r["gpu_layers"])+int(r["phone_layers"]) == 64
        winner = json.loads((out / "layout-plan.json").read_text())["best"]
        assert winner["layout"] == rows[0]["layout"]
        assert all(float(a["mean_predicted_ms"]) <= float(b["mean_predicted_ms"])
                   for a, b in zip(rows, rows[1:]))
        # A truncated profile must never enter the search.
        p = root / "0" / "profile.jsonl"
        p.write_text("\n".join(p.read_text().splitlines()[:-1])+"\n", encoding="utf-8")
        try:
            read_profile(root/"0")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted incomplete profile")
    print("layout plan regression PASS")


if __name__ == "__main__":
    main()
