"""Exercise mixed endpoint calibration and refinement using the CPU scorer."""
import itertools
import json
from pathlib import Path
import sys
import tempfile

from auto_layout_plan import DEFAULT_32B
from run_layout_plan import interior_moves, main, parse_layout
from test_layout_plan import synthetic, read_csv


def test_search(root, exe):
    pilots = [root / "a", root / "b"]
    for path, layout in zip(pilots, DEFAULT_32B):
        synthetic(path, layout, True)
    reference = None
    for mode, screen in [("none", "bound"), ("head", "bound"), ("tail", "bound"),
                         ("full", "bound"), ("full", "none")]:
        out = root / (mode + "-" + screen)
        main(["--exe", exe, "--profile-dirs", *map(str, pilots), "--out", str(out),
              "--bandwidth-mbps", "800", "--layout-screen", screen, "--pipeline-refine", mode,
              "--phone-min", "15", "--extra-windows", "0", "--lengths", "92", "335",
              "--cycles-min", "3", "--cycles-max", "3"])
        def read(name):
            return json.loads((out / name).read_text())
        before = read("layout-before-refine.json")
        after = read("layout-after-refine.json")
        if reference is None:
            reference = before
        assert before == reference
        assert after["best_by_cycle"] == read("layout-plan.json")["best_by_cycle"]
        assert after["best"]["mean_predicted_ms"] <= before["best"]["mean_predicted_ms"]
        specs = read_csv(out / "layout-screening.csv")
        pairs = {(r[0][1], r[-1][1]) for r in (parse_layout(x["layout"]) for x in specs)}
        first = [6, 7, 8] if mode in ("head", "full") else [8]
        last = [6, 7, 8] if mode in ("tail", "full") else [8]
        assert pairs == set(itertools.product(first, last))
        assert len(specs) == len({x["layout"] for x in specs})
        for r in read_csv(out / "refinement-trace.csv"):
            total = sum(float(r["mean_"+k+"_ms"]) for k in ("fill", "phone_busy", "phone_idle", "drain"))
            assert abs(total-float(r["mean_predicted_ms"])) < 1e-5
            assert float(r["saved_ms"]) >= 0
        if mode == "full":
            assert any(r["phase"].startswith("interior-") for r in specs)
            if screen == "bound":
                bounded = after
            else:
                assert after == bounded


if __name__ == "__main__":
    moves = set(interior_moves("G6,P4,G6,G8,P4,G8", 6, 8, 2))
    assert moves == {"G6,P4,G7,G7,P4,G8", "G6,P4,G8,G6,P4,G8"}
    with tempfile.TemporaryDirectory() as tmp:
        test_search(Path(tmp), sys.argv[1])
    print("pipeline refinement PASS")
