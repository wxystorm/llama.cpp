"""CPU-only synthetic profile and end-to-end layout search regression."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from run_layout_plan import (WIDTHS, chunk_widths, chunk_work, layout_proxy, parse_layout,
                             read_profile, session_loads)

HERE = Path(__file__).resolve().parent
LAYOUTS = ("G8,P1,G6,P2,G8,P5,G6,P12,G8,G8", "G8,G8,G8,G8,G8,P16,G8")


def synthetic(directory, layout, coalesce=False):
    directory.mkdir()
    config = dict(layout=layout, model={"path":"synthetic"}, exe={"path":"synthetic"},
                  threads=8, planner=True, runtime_ablation="full", planner_ablation="full",
                  backend="cuda", banks=2, resident=1, mmap=False, bank_reuse="1", window=16,
                  coalesce_tail=coalesce, ip="127.0.0.1", port=50052, profiles=[])
    (directory / "run-config.json").write_text(json.dumps({"config":config}), encoding="utf-8")
    (directory / "requests.jsonl").write_text(json.dumps(dict(
        index=1, prompt="prompt_1024_10.txt", status="PASS",
        runtime_layout=layout, prefill_ms=2000))+"\n", encoding="utf-8")
    rows = []
    widths = WIDTHS + ((320,) if coalesce else ())
    for w in widths:
        for i, (d, n) in enumerate(parse_layout(layout)):
            rows.append(dict(region=i, width=w, chunks=4,
                             compute_ms=n*(1+w/40)*(1 if d == "G" else 2),
                             link_ms=1+w/3, refill_ms=15*n if d == "G" else 0))
    rows.append(dict(samples=len(widths), elapsed_ms=1000))
    (directory / "profile.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def run_search(exe, root, mode, extra):
    out = root / mode
    subprocess.run([sys.executable, str(HERE / "run_layout_plan.py"), "--exe", str(exe),
                    "--profile-dirs", str(root/"0"), str(root/"1"), "--out", str(out),
                    "--bandwidth-mbps", "300", "--layout-screen", mode,
                    "--balance-min", "2", "--balance-max", "4", "--work-anchors", "1",
                    "--cycles-max", "6", "--extra-windows", "0", *extra], check=True)
    decision = json.loads((out / "layout-plan.json").read_text())
    screening = read_csv(out / "layout-screening.csv")
    selected = {r["layout"] for r in screening if r["selected"] == "True"}
    ranked = read_csv(out / "layout-ranking.csv")
    predictions = {(r["layout"], r["tokens"]): r
                   for r in read_csv(out / "candidate-predictions.csv")}
    assert selected == {r["layout"] for r in ranked}
    assert decision["scored"] == len(ranked) == len(selected)
    assert decision["candidates"] == len(screening)
    assert decision["best"]["layout"] == ranked[0]["layout"]
    assert decision["dag_chunk_evaluations"] == sum(int(r["tried"]) - int(r["pruned"]) for r in predictions.values())
    assert decision["search_ms"] >= decision["dag_ms"] + decision["screening_ms"]
    assert all(float(a["mean_predicted_ms"]) <= float(b["mean_predicted_ms"])
               for a, b in zip(ranked, ranked[1:]))
    for k, stats in decision["screening_by_cycle"].items():
        group = [r for r in screening if int(r["cycles"]) == int(k)]
        assert len(group) == stats["generated"]
        assert sum(r["selected"] == "True" for r in group) == stats["selected"]
        assert stats["selected"] >= 1
        if mode == "balance":
            assert stats["selected"] <= 5
            assert sum(r["reason"] == "work_anchor" for r in group) == stats["work_anchors"]
        elif mode == "work":
            assert all(r["reason"] == "work_only" for r in group if r["selected"] == "True")
            assert set(r["layout"] for r in group if r["selected"] == "True") == {
                r["layout"] for r in sorted(group, key=lambda r: (float(r["work_proxy_ms"]), r["layout"]))[:stats["selected"]]}
    return decision, ranked, predictions


def check_modes(exe, root, layouts, extra, layers, coalesce):
    root.mkdir()
    for i, layout in enumerate(layouts):
        synthetic(root / str(i), layout, coalesce)
    none, rows, full = run_search(exe, root, "none", extra)
    bounded, _, partial = run_search(exe, root, "bound", extra)
    assert bounded["best_by_cycle"] == none["best_by_cycle"]
    assert bounded["dag_chunk_evaluations"] <= none["dag_chunk_evaluations"]
    for key, r in partial.items():
        if not r["layout_bound_ms"]:
            assert all(r[k] == full[key][k] for k in r if k != "pruned"), (r, full[key])
    balance, _, retained = run_search(exe, root, "balance", extra)
    work, _, work_retained = run_search(exe, root, "work", extra)
    assert none["scored"] == none["candidates"]
    assert 0 < balance["scored"] == work["scored"] < none["scored"]
    assert balance["dag_chunk_evaluations"] == work["dag_chunk_evaluations"] < none["dag_chunk_evaluations"]
    assert balance["screening_by_cycle"] == work["screening_by_cycle"]
    assert set(none["best_by_cycle"]) == set(balance["best_by_cycle"]) == set(work["best_by_cycle"])
    for decision, preds in [(balance, retained), (work, work_retained)]:
        assert decision["best"]["mean_predicted_ms"] >= none["best"]["mean_predicted_ms"]
        assert all(r == full[k] for k, r in preds.items())
    for r in rows:
        regions = parse_layout(r["layout"])
        assert sum(n for _, n in regions) == layers
        assert max(n for d, n in regions if d == "G") <= (8 if layers == 64 else 6)
        assert int(r["gpu_layers"])+int(r["phone_layers"]) == layers
    print(f"{layers} layers: {none['scored']} -> {balance['scored']} DAG candidates; "
          f"DAG evaluations {none['dag_chunk_evaluations']} -> {balance['dag_chunk_evaluations']}",
          flush=True)
    return rows


def main():
    exe = Path(sys.argv[1]).resolve()
    assert session_loads(parse_layout(LAYOUTS[1]), 4, "legacy") == [4,4,4,4]
    assert chunk_work([(16, 2), (32, 4)], 35, 16) == 6
    assert 34 in chunk_widths(102, 320, True, True)
    assert 34 not in chunk_widths(102, 256, False, True)
    # Only 16-token chunks: GPU work=12, phone work=24, link=4 per direction.
    e, work = layout_proxy([("G", 1), ("P", 1), ("G", 1)], [3, 3],
                           [(16, 2, [3, 12, 3])], [32], False)
    assert abs(e-12/28) < 1e-12 and work == 24
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "32b"
        rows = check_modes(exe, root, LAYOUTS,
                           ["--phone-min", "12", "--phone-max", "16", "--lengths", "96", "512"],
                           64, False)
        assert len({int(r["phone_layers"]) for r in rows}) > 1
        assert {int(r["cycles"]) for r in rows} == set(range(1, 7))
        check_modes(exe, Path(t)/"24b",
                    ("G5,P1,G6,P2,G4,P3,G4,P6,G4,G5", "G5,G5,G5,P10,G5,G5,G5"),
                    ["--layers", "40", "--gpu-window-max", "6", "--phone-min", "6",
                     "--phone-max", "12", "--lengths", "93", "342", "1321"], 40, True)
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
