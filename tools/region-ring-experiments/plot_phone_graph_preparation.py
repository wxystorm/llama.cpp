#!/usr/bin/env python3
"""Analyze optional phone-side graph preparation spans. Python stdlib only."""
import argparse
import csv
import html
import json
import re
from collections import defaultdict
from pathlib import Path

TRACE = re.compile(r"\[(PHONE_GRAPH_PREP_TRACE|PHONE_GRAPH_MEMORY_TRACE)\]\s+(.*)")
FIELDS = re.compile(r"([A-Za-z_]+)=([^\s]+)")
NUMERIC = ("run", "region", "layer", "chunk", "begin_us", "end_us", "bytes")
COLUMNS = ("run", "region", "layer", "chunk", "backend", "lane", "phase",
           "begin_us", "end_us", "duration_ms", "bytes")


def parse(lines):
    rows = []
    for line_no, line in enumerate(lines, 1):
        m = TRACE.search(line)
        if not m:
            continue
        row = dict(FIELDS.findall(m.group(2)))
        if row.get("clock") != "PHONE_GGML_TIME_US":
            raise ValueError(f"line {line_no}: missing/wrong clock")
        if m.group(1) == "PHONE_GRAPH_MEMORY_TRACE":
            row.update(lane="MEMORY", run="", region="", layer="", chunk="")
        for field in NUMERIC:
            if row.get(field, "") != "":
                row[field] = int(row[field])
        if not all(key in row for key in ("lane", "phase", "backend", "begin_us", "end_us", "bytes")):
            raise ValueError(f"line {line_no}: incomplete trace span")
        if row["end_us"] < row["begin_us"]:
            raise ValueError(f"line {line_no}: negative interval")
        row["duration_ms"] = (row["end_us"] - row["begin_us"]) / 1000
        rows.append(row)
    return sorted(rows, key=lambda r: (r["begin_us"], r["end_us"]))


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def intersection(a, b):
    a, b = union(a), union(b)
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def ms(intervals):
    return sum(b - a for a, b in union(intervals)) / 1000


def spans(rows, lane, phase, backend=None):
    return [(r["begin_us"], r["end_us"]) for r in rows
            if r["lane"] == lane and r["phase"] == phase
            and (backend is None or r["backend"] == backend)]


def summarize(selected, all_rows):
    # Waiters are already selected compute jobs, not all input-ready jobs.
    # Compute waits can overlap holds of other runs on the same mutex, so use
    # all prep holds from this ONE phone process. GLOBAL is a mutex key.
    keys = sorted({r["backend"] for r in selected
                   if r["phase"] in ("LOCK_WAIT", "LOCK_HOLD")})
    summary = []
    waits, conflicts, prep_waits, reverse_conflicts = [], [], [], []
    for key in keys:
        cw = spans(selected, "COMPUTE", "LOCK_WAIT", key)
        ph = spans(all_rows, "PREP", "LOCK_HOLD", key)
        pw = spans(selected, "PREP", "LOCK_WAIT", key)
        ch = spans(all_rows, "COMPUTE", "LOCK_HOLD", key)
        own_ch = spans(selected, "COMPUTE", "LOCK_HOLD", key)
        nc = spans(selected, "COMPUTE", "NPU_COMPUTE_SYNC",
                   None if key == "GLOBAL" else key)
        conflict = intersection(cw, ph)
        reverse = intersection(pw, ch)
        waits.extend(cw)
        conflicts.extend(conflict)
        prep_waits.extend(pw)
        reverse_conflicts.extend(reverse)
        summary.append(dict(lock=key,
            compute_lock_wait_ms=ms(cw),
            compute_wait_overlapping_prep_hold_ms=ms(conflict),
            prep_lock_wait_ms=ms(pw),
            prep_wait_overlapping_compute_hold_ms=ms(reverse),
            compute_lock_hold_ms=ms(own_ch),
            local_compute_sync_inside_hold_ms=ms(intersection(own_ch, nc))))
    totals = dict(
        compute_lock_wait_union_ms=ms(waits),
        compute_wait_overlapping_prep_hold_union_ms=ms(conflicts),
        prep_lock_wait_union_ms=ms(prep_waits),
        prep_wait_overlapping_compute_hold_union_ms=ms(reverse_conflicts),
        npu_compute_sync_union_ms=ms(spans(selected, "COMPUTE", "NPU_COMPUTE_SYNC")),
        cpu_build_overlapping_compute_ms=ms(intersection(
            spans(selected, "PREP", "CPU_BUILD_SIDE"),
            spans(selected, "COMPUTE", "NPU_COMPUTE_SYNC"))))
    return summary, totals


COLORS = {
    "LOCK_WAIT": "#d62728", "LOCK_HOLD": "#64748b",
    "CPU_BUILD_SIDE": "#2563eb", "WEIGHT_LOOKUP_LOAD": "#8c564b",
    "KV_METADATA": "#a78bfa", "KV_ALLOC_BIND": "#7c3aed",
    "KV_CLEAR": "#c084fc", "SIZE_ESTIMATE": "#94a3b8",
    "ARENA_ALLOC_MAP": "#f97316", "ARENA_REUSE": "#84cc16",
    "TENSOR_BIND": "#eab308", "PRIVATE_ALLOC_BIND": "#ea580c",
    "SIDE_INPUT_WRITE": "#f59e0b", "PREP_BACKEND_SYNC": "#ec4899",
    "OP_CHECK": "#0e7490", "NODE_LOWER_REGISTER": "#14b8a6",
    "GRAPH_PUBLISH": "#0284c7", "RPCMEM_ALLOC": "#f97316",
    "RPCMEM_TO_FD": "#a855f7", "FASTRPC_MMAP": "#d97706",
    "INPUT_RESTORE_UPLOAD_SYNC": "#38bdf8",
    "NPU_COMPUTE_SYNC": "#16a34a", "OUTPUT_COPY": "#0f766e",
}


def timeline_svg(rows, origin, start_ms, end_ms, run):
    begin = origin + int(start_ms * 1000)
    end = origin + int(end_ms * 1000)
    visible = [r for r in rows if r["end_us"] >= begin and r["begin_us"] <= end]
    tracks = defaultdict(list)
    for r in visible:
        kind = "LOCK" if r["phase"] in ("LOCK_WAIT", "LOCK_HOLD") else "STAGE"
        tracks[(r["backend"], r["lane"], kind)].append(r)
    order = {"PREP": 0, "MEMORY": 1, "COMPUTE": 2}
    keys = sorted(tracks, key=lambda k: (k[0], order.get(k[1], 9), k[2]))
    left, width, row_h = 220, 1500, 26
    top = 65
    phases = sorted({r["phase"] for r in visible})
    legend_cols = 4
    legend_h = 22 * ((len(phases) + legend_cols - 1) // legend_cols)
    height = top + len(keys) * row_h + 40 + legend_h
    full_width = left + width + 30
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{full_width}" height="{height}" viewBox="0 0 {full_width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial,sans-serif" font-size="12" fill="#17212b">',
           f'<text x="16" y="22" font-size="17" font-weight="bold">Phone graph preparation and execution | run {run}</text>',
           '<text x="16" y="40">Phone monotonic clock; hover over bars for exact intervals. Lock holds include publication and host overhead.</text>']
    coord = lambda us: left + (us - begin) / (end - begin) * width
    for i in range(11):
        x = left + i * width / 10
        t = start_ms + (end_ms - start_ms) * i / 10
        svg.append(f'<path d="M{x:.2f} {top-4} V{top+len(keys)*row_h}" stroke="#e2e8f0"/>')
        svg.append(f'<text x="{x:.2f}" y="{top-9}" text-anchor="middle" font-size="10">{t:.1f} ms</text>')
    for i, key in enumerate(keys):
        y = top + i * row_h
        svg.append(f'<text x="12" y="{y+16}">{html.escape(" / ".join(key))}</text>')
        for r in tracks[key]:
            a, b = max(begin, r["begin_us"]), min(end, r["end_us"])
            x, w = coord(a), max(0.7, coord(b) - coord(a))
            tooltip = " ".join(f"{k}={r.get(k, '')}" for k in COLUMNS)
            color = COLORS.get(r["phase"], "#64748b")
            svg.append(f'<rect x="{x:.3f}" y="{y+3}" width="{w:.3f}" height="18" fill="{color}" opacity="0.86"><title>{html.escape(tooltip)}</title></rect>')
    ly = top + len(keys)*row_h + 24
    for i, phase in enumerate(phases):
        x = 14 + (i % legend_cols) * ((full_width-28)/legend_cols)
        y = ly + (i // legend_cols) * 22
        svg.append(f'<rect x="{x}" y="{y}" width="12" height="12" fill="{COLORS.get(phase, "#64748b")}"/>')
        svg.append(f'<text x="{x+17}" y="{y+11}" font-size="11">{html.escape(phase)}</text>')
    svg.append("</g></svg>")
    return "\n".join(svg)


def self_test():
    assert union([(2, 5), (3, 7), (8, 9)]) == [(2, 7), (8, 9)]
    assert intersection([(0, 10), (15, 20)], [(5, 16)]) == [(5, 10), (15, 16)]
    def line(lane, phase, backend, a, b):
        return (f"[PHONE_GRAPH_PREP_TRACE] clock=PHONE_GGML_TIME_US "
                f"lane={lane} phase={phase} backend={backend} run=1 region=2 "
                f"layer=3 chunk=0 begin_us={a} end_us={b} bytes=0")
    rows = parse([line("PREP", "LOCK_HOLD", "HTP0", 0, 7000),
                  line("COMPUTE", "LOCK_WAIT", "HTP0", 2000, 9000),
                  line("PREP", "LOCK_HOLD", "HTP1", 0, 9000),
                  line("COMPUTE", "LOCK_HOLD", "HTP0", 9000, 20000),
                  line("COMPUTE", "NPU_COMPUTE_SYNC", "HTP0", 10000, 17000)])
    by_key, totals = summarize(rows, rows)
    assert totals["compute_lock_wait_union_ms"] == 7
    assert totals["compute_wait_overlapping_prep_hold_union_ms"] == 5
    assert totals["npu_compute_sync_union_ms"] == 7
    assert by_key[0]["local_compute_sync_inside_hold_ms"] == 7
    assert "<svg" in timeline_svg(rows, 0, 0, 20, 1)
    print("PASS: interval union/intersection, parsing, lock attribution, SVG")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", nargs="?", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--run", type=int, help="run ID; default latest with compute")
    p.add_argument("--start-ms", type=float, default=0)
    p.add_argument("--end-ms", type=float, default=None)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.log is None or args.out is None:
        p.error("log and --out are required")
    # Use a log from exactly one phone process (do not concatenate restarts).
    rows = parse(args.log.read_text(encoding="utf-8", errors="replace").splitlines())
    runs = {r["run"] for r in rows if r["lane"] == "COMPUTE" and r.get("run") != ""}
    if not runs:
        p.error("no compute spans; check trace flag and complete phone log")
    run = args.run if args.run is not None else max(runs, key=lambda k: max(
        r["end_us"] for r in rows if r.get("run") == k))
    if run not in runs:
        p.error(f"run {run} has no compute spans; available runs: {sorted(runs)}")
    selected = [r for r in rows if r.get("run") == run]
    origin = min(r["begin_us"] for r in selected)
    stop = max(r["end_us"] for r in selected)
    # Raw memory events have no run tag, include only within the run window.
    # They may include allocations unrelated to graphs.
    memory = [r for r in rows if r["lane"] == "MEMORY"
              and r["end_us"] >= origin and r["begin_us"] <= stop]
    visible = sorted(selected + memory, key=lambda r: r["begin_us"])
    summary, totals = summarize(selected, rows)
    phases = defaultdict(list)
    for r in visible:
        phases[(r["lane"], r["phase"], r["backend"])].append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    def write_csv(name, fields, data):
        with (args.out / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)
    write_csv("spans.csv", COLUMNS, visible)
    if summary:
        write_csv("lock-summary.csv", list(summary[0]), summary)
    write_csv("phase-summary.csv", ("lane", "phase", "backend", "count",
        "sum_ms", "union_ms", "bytes_sum"), [
        dict(lane=k[0], phase=k[1], backend=k[2], count=len(v),
             sum_ms=sum(r["duration_ms"] for r in v),
             union_ms=ms([(r["begin_us"], r["end_us"]) for r in v]),
             bytes_sum=sum(r["bytes"] for r in v))
        for k, v in sorted(phases.items())])
    end_ms = args.end_ms if args.end_ms is not None else (stop-origin)/1000
    if end_ms <= args.start_ms:
        p.error("--end-ms must exceed --start-ms")
    (args.out / "timeline.svg").write_text(
        timeline_svg(visible, origin, args.start_ms, end_ms, run), encoding="utf-8")
    result = dict(run=run, origin_us=origin, observed_window_ms=(stop-origin)/1000,
                  trace_spans=len(selected), raw_memory_spans=len(memory),
                  available_compute_runs=sorted(runs), **totals)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
