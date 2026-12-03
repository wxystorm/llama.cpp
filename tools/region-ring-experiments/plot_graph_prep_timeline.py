#!/usr/bin/env python3
"""Plot Phone graph-preparation and HTP execution spans from stderr logs.

All timestamps are PHONE_GGML_TIME_US monotonic timestamps. Do not merge
traces from different RUNs or devices; the script filters one run by default.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

TRACE_RE = re.compile(r"\[PHONE_GRAPH_PREP_TRACE\]\s+(.*)")
FIELD_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")

COLORS = {
    "CPU_BUILD_SIDE": "#d97706",
    "KV_METADATA": "#a16207",
    "KV_ALLOC_BIND": "#ca8a04",
    "KV_CLEAR": "#eab308",
    "SIZE_ESTIMATE": "#a3a3a3",
    "ARENA_ALLOC_MAP": "#f59e0b",
    "ARENA_REUSE": "#0d9488",
    "TENSOR_BIND": "#0f766e",
    "NODE_LOWER_REGISTER": "#7c3aed",
    "CHUNK_GRAPH_COMPILED": "#7c3aed",
    "GRAPH_PUBLISH": "#6d28d9",
    "LEGACY_CONTEXT_CREATE": "#d97706",
    "LEGACY_GRAPH_MIRROR": "#ea580c",
    "LEGACY_TEMP_BUFFER_ALLOC": "#ca8a04",
    "LEGACY_INPUT_COPY": "#0d9488",
    "LEGACY_OP_CHECK": "#64748b",
    "RPC_GRAPH_RECONSTRUCT": "#f97316",
    "NPU_COMPUTE_SYNC": "#2563eb",
    "OUTPUT_COPY": "#0891b2",
    "LOCK_WAIT": "#dc2626",
    "LOCK_HOLD": "#64748b",
}

def parse(path):
    events = []
    with open(path, "r", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            m = TRACE_RE.search(line)
            if not m:
                continue
            fields = dict(FIELD_RE.findall(m.group(1)))
            if fields.get("clock") != "PHONE_GGML_TIME_US":
                continue
            try:
                for key in ("run", "region", "layer", "chunk", "begin_us", "end_us"):
                    fields[key] = int(fields[key])
                fields["bytes"] = int(fields.get("bytes", "0"))
            except (KeyError, ValueError):
                continue
            fields["line"] = line_no
            events.append(fields)
    return events

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="Phone stderr/stdout log containing PHONE_GRAPH_PREP_TRACE")
    ap.add_argument("--run", type=int, help="filter by run_id")
    ap.add_argument("--out", default="graph_prep_timeline", help="output prefix")
    ap.add_argument("--include-lock-hold", action="store_true",
                    help="draw lock-hold spans (can make chart dense)")
    args = ap.parse_args()

    events = parse(args.log)
    if args.run is not None:
        events = [e for e in events if e["run"] == args.run]
    if not events:
        raise SystemExit("No matching PHONE_GRAPH_PREP_TRACE events found")

    spans = [e for e in events if e["end_us"] > e["begin_us"]]
    marks = [e for e in events if e["end_us"] == e["begin_us"]]
    base = min(e["begin_us"] for e in events)
    for e in spans + marks:
        e["start_ms"] = (e["begin_us"] - base) / 1000.0
        e["end_ms"] = (e["end_us"] - base) / 1000.0
        e["duration_ms"] = (e["end_us"] - e["begin_us"]) / 1000.0

    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = prefix.with_name(prefix.name + "_events.csv")
    fields = ["lane", "phase", "backend", "run", "region", "layer", "chunk",
              "begin_us", "end_us", "duration_ms", "bytes", "line"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for e in sorted(events, key=lambda x: (x["begin_us"], x["line"])):
            writer.writerow(e)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError as exc:
        raise SystemExit("matplotlib is required to render PNG; CSV was written") from exc

    lanes = defaultdict(list)
    for e in spans:
        phase = e["phase"]
        if phase == "LOCK_HOLD" and not args.include_lock_hold:
            continue
        if phase in ("REGION_PREP_TOTAL", "LEGACY_PREP_TOTAL", "LEGACY_CHUNK_TOTAL"):
            continue
        if phase == "LOCK_WAIT":
            label = f'{e["lane"]} {e["backend"]} lock wait'
        elif phase == "LOCK_HOLD":
            label = f'{e["lane"]} {e["backend"]} lock hold'
        else:
            label = f'{e["lane"]} {e["backend"]}'
        lanes[label].append(e)

    # Keep lane order stable and place compute/prepare lanes together.
    lane_names = sorted(lanes, key=lambda x: (0 if x.startswith("COMPUTE") else
                                               1 if x.startswith("PREP") else 2, x))
    fig_h = max(4.0, 0.62 * len(lane_names) + 1.8)
    fig, ax = plt.subplots(figsize=(18, fig_h))
    for y, lane in enumerate(lane_names):
        for e in lanes[lane]:
            phase = e["phase"]
            color = COLORS.get(phase, "#94a3b8")
            start, width = e["start_ms"], max(e["duration_ms"], 0.15)
            rect = patches.Rectangle((start, y - 0.28), width, 0.56,
                                     facecolor=color, edgecolor="black",
                                     linewidth=0.25, alpha=0.88)
            ax.add_patch(rect)
            if width >= 12:
                suffix = ""
                if e["chunk"] >= 0:
                    suffix = f' C{e["chunk"]}'
                elif e["layer"] >= 0:
                    suffix = f' L{e["layer"]}'
                ax.text(start + width / 2, y, phase + suffix,
                        ha="center", va="center", fontsize=6, color="white",
                        clip_on=True)
    ax.set_yticks(range(len(lane_names)))
    ax.set_yticklabels(lane_names, fontsize=8)
    ax.set_ylim(-0.7, len(lane_names) - 0.3)
    max_ms = max(e["end_ms"] for e in spans) if spans else 1
    ax.set_xlim(0, max_ms * 1.01)
    ax.set_xlabel("Phone monotonic time from first trace event (ms)")
    ax.set_title("Phone Graph Preparation / HTP Compute Timeline")
    ax.grid(axis="x", alpha=0.25)
    ax.invert_yaxis()

    # Readiness/need markers are shown as vertical lines, grouped by event.
    marker_styles = {
        "GRAPH_PREP_NEED": ("--", "#dc2626"),
        "GRAPH_NEED": (":", "#b91c1c"),
        "GRAPH_READY": ("-", "#16a34a"),
        "RPC_GRAPH_READY": ("-", "#ea580c"),
        "REGION_PREP_READY": ("-.", "#15803d"),
        "SESSION_LOCK_ACQUIRED": ("--", "#7c3aed"),
        "NPU_COMPUTE_BEGIN": ("-", "#1d4ed8"),
    }
    for e in marks:
        style = marker_styles.get(e["phase"])
        if style:
            ax.axvline(e["start_ms"], color=style[1], linestyle=style[0],
                       linewidth=0.65, alpha=0.28)

    legend_handles = []
    used = set()
    for phase, color in COLORS.items():
        if phase in used:
            continue
        legend_handles.append(patches.Patch(color=color, label=phase))
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.10), ncol=5, fontsize=7,
                  frameon=False)
    fig.tight_layout()
    png_path = prefix.with_name(prefix.name + "_timeline.png")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    print(f"events={len(events)} spans={len(spans)} marks={len(marks)}")
    print(f"CSV: {csv_path}")
    print(f"PNG: {png_path}")

if __name__ == "__main__":
    main()
