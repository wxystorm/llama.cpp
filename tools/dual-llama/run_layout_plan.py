"""Search G/P placement from live Dual-llama calibration, without inference."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

WIDTHS = (16, 24, 32, 64, 96, 128, 192, 256)
# Keep in sync with cycle_profile::choose and first_cycle_chunk_candidates.
CHUNK_GRID = (32, 48, 64, 80, 96, 112, 128, 160, 192, 256)
LENGTHS = (92, 189, 335, 830, 1250)
REFERENCE = "G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8"


def parse_layout(spec):
    if not re.fullmatch(r"G[1-9][0-9]*(?:,[GP][1-9][0-9]*)*,G[1-9][0-9]*", spec):
        raise ValueError(f"Unsupported layout: {spec}")
    regions = [(x[0], int(x[1:])) for x in spec.split(",")]
    if not any(d == "P" for d, _ in regions) or any(
        a[0] == b[0] == "P" for a, b in zip(regions, regions[1:])
    ):
        raise ValueError(f"Unsupported layout: {spec}")
    return regions


def session_loads(regions, sessions, mapping):
    loads = [0] * sessions
    offset = rank = 0
    for dev, n in regions:
        if dev != "P":
            continue
        local = min(sessions, n)
        rotate = rank % sessions if mapping == "rpc" else offset
        for i in range(n):
            index = i % local if mapping == "rpc" else i * local // n
            loads[(rotate + index) % sessions] += 1
        rank += 1
        offset = (offset + n) % sessions
    return loads


def read_profile(directory):
    cfg = json.loads((directory / "run-config.json").read_text(encoding="utf-8"))["config"]
    expected = dict(planner=True, planner_ablation="full", runtime_ablation="full",
                    backend="cuda", banks=2, resident=1, mmap=False, bank_reuse="1", window=16)
    if any(cfg.get(k) != v for k, v in expected.items()) or cfg.get("profiles"):
        raise ValueError(f"Expected live Full two-bank CPU-resident CUDA calibration: {directory}")
    regions = parse_layout(cfg["layout"])
    widths = WIDTHS + ((320,) if cfg["coalesce_tail"] else ())
    raw = (directory / "profile.jsonl").read_bytes()
    values = {}
    completed = []
    for line in raw.decode("utf-8-sig").splitlines():
        row = json.loads(line)
        if "region" not in row:
            completed.append(int(row["samples"]))
            continue
        key = int(row["width"]), int(row["region"])
        vals = tuple(float(row[k]) for k in ("compute_ms", "link_ms", "refill_ms"))
        if (key in values or key[0] not in widths or not 0 <= key[1] < len(regions)
                or not all(math.isfinite(v) for v in vals)
                or min(vals[:2]) <= 0 or vals[2] < 0):
            raise ValueError(f"Invalid profile row {key}: {directory}")
        if regions[key[1]][0] == "G" and vals[2] <= 0:
            raise ValueError(f"Missing GPU refill: {directory}, {key}")
        values[key] = vals
    if completed != [len(widths)] or len(values) != len(widths) * len(regions):
        raise ValueError(f"Incomplete or duplicate calibration: {directory}")
    for w in widths:
        if len({values[w, i][1] for i in range(len(regions))}) != 1:
            raise ValueError(f"Inconsistent link sample {w}: {directory}")
    # A complete short calibration alone does not certify that the layout fits
    # with a long prompt. Require the longest-prompt pilot to finish too.
    pilots = [json.loads(line) for line in
              (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    if (len(pilots) != 1 or pilots[0].get("index") != 1
            or pilots[0].get("status") != "PASS"
            or pilots[0].get("prompt") != "prompt_1024_10.txt"
            or pilots[0].get("runtime_layout") != cfg["layout"]
            or not math.isfinite(float(pilots[0]["prefill_ms"]))
            or float(pilots[0]["prefill_ms"]) <= 0):
        raise ValueError(f"Expected one successful longest-prompt pilot: {directory}")
    return cfg, regions, widths, values, hashlib.sha256(raw).hexdigest()


def role(regions, i):
    if regions[i][0] == "P":
        return "P"
    return "first" if i == 0 else "last" if i == len(regions) - 1 else "G"


def interpolate(points, depth):
    """Interpolate depth at fixed width; below measured minimum use its cost."""
    pts = sorted((n, statistics.median(v)) for n, v in points.items())
    if not pts or depth > pts[-1][0]:
        raise ValueError(f"Unprofiled region depth {depth}: {pts}")
    for j, (n, t) in enumerate(pts):
        if depth <= n:
            if depth == n or j == 0:
                return t
            n0, t0 = pts[j - 1]
            return t0 + (t - t0) * (depth - n0) / (n - n0)


def equal_split(total, count, reverse=False):
    q, r = divmod(total, count)
    parts = [q + (i < r) for i in range(count)]
    return parts[::-1] if reverse else parts


def placements(windows, k):
    # Prefer roughly spaced boundaries but retain endpoint-biased variants.
    choices = list(itertools.combinations(range(1, windows), k))
    def rank(gaps):
        edges = (0,) + gaps + (windows,)
        return (sum((b-a)**2 for a, b in zip(edges, edges[1:])), gaps)
    ordered = sorted(choices, key=rank)
    return list(dict.fromkeys(ordered[:3] + [choices[0], choices[-1]]))


def phone_splits(total, k):
    for p in (equal_split(total, k), equal_split(total, k, True)):
        yield p
    if k >= 3 and total >= k + 2:
        # A shorter first/last region and wider middle regions.
        edge = max(1, total // k - 1)
        yield [edge] + equal_split(total - 2*edge, k-2) + [edge]


def generate(args, first, last, pcap, session_cap, known):
    layouts = set()
    def add(regions):
        gpu = [n for d, n in regions if d == "G"]
        phone = [n for d, n in regions if d == "P"]
        if (sum(gpu)+sum(phone) != args.layers or gpu[0] != first or gpu[-1] != last
                or max(gpu) > args.gpu_window_max or max(phone) > pcap
                or not args.phone_min <= sum(phone) <= args.phone_max
                or not args.cycles_min <= len(phone) <= args.cycles_max
                or max(session_loads(regions, args.sessions, args.htp_mapping)) > session_cap):
            return
        layouts.add(",".join(f"{d}{n}" for d, n in regions))
    for ptotal in range(args.phone_min, args.phone_max + 1):
        remaining = args.layers - ptotal - first - last
        if remaining <= 0:
            continue
        min_inner = math.ceil(remaining / args.gpu_window_max)
        for inner in range(min_inner, min(min_inner + args.extra_windows, remaining) + 1):
            for reverse in (False, True):
                gpu = [first] + equal_split(remaining, inner, reverse) + [last]
                if min(gpu) <= 0:
                    continue
                for k in range(args.cycles_min, min(args.cycles_max, len(gpu)-1, ptotal) + 1):
                    for gaps in placements(len(gpu), k):
                        for phone in phone_splits(ptotal, k):
                            if max(phone) > pcap:
                                continue
                            placed = dict(zip(gaps, phone))
                            regions = []
                            for i, n in enumerate(gpu, 1):
                                regions.append(("G", n))
                                if i in placed:
                                    regions.append(("P", placed[i]))
                            add(regions)
    for spec in known:
        add(parse_layout(spec))
    return sorted(layouts)


def chunk_widths(total, max_width, coalesce, gpu):
    grid = ((16, 24) if total <= 256 else ()) + CHUNK_GRID
    result = set()
    for w in grid:
        if w > max_width or (2*w if gpu else w) > total:
            continue
        full, tail = divmod(total, w)
        if coalesce and full and 0 < tail <= w // 4:
            effective = (total + full - 1) // full
            if effective <= w + w // 4:
                w = effective
        if w <= max_width:
            result.add(w)
    return sorted(result)


def sample_at(samples, width):
    """Same width interpolation as cycle_profile::estimate."""
    prev = None
    for w, ms in samples:
        if width <= w:
            if prev is None or width == w:
                return ms
            w0, ms0 = prev
            return ms0 + (ms - ms0) * (width - w0) / (w - w0)
        prev = w, ms
    raise ValueError(f"Unprofiled chunk width {width}")


def chunk_work(samples, total, width):
    full, tail = divmod(total, width)
    return full * sample_at(samples, width) + (sample_at(samples, tail) if tail else 0)


def layout_proxy(regions, refill_ms, samples, lengths, coalesce):
    """Cheap workload proxies, not a replacement for the event DAG."""
    cycles = sum(d == "P" for d, _ in regions)
    gpu = [(w, sum(t for (d, _), t in zip(regions, ts) if d == "G"))
           for w, _, ts in samples]
    phone = [(w, sum(t for (d, _), t in zip(regions, ts) if d == "P"))
             for w, _, ts in samples]
    link = [(w, t) for w, t, _ in samples]
    refill = sum(refill_ms[2:])  # two initially preloaded GPU banks
    errors, works = [], []
    for n in lengths:
        gs = [chunk_work(gpu, n, w) for w in chunk_widths(n, samples[-1][0], coalesce, True)]
        ps = [(chunk_work(phone, n, w), cycles * chunk_work(link, n, w))
              for w in chunk_widths(n, samples[-1][0], coalesce, False)]
        if not gs or not ps:
            raise ValueError(f"No supported proxy chunk widths for {n} tokens")
        errors.append(min(abs(g-p) / (max(g, p)+transfer)
                          for g in gs for p, transfer in ps))
        works.append(min(max(g, p, transfer, refill)
                         for g in gs for p, transfer in ps))
    return statistics.mean(errors), statistics.mean(works)


def screen_layouts(a, profiles_by_layout, coalesce):
    """Screen within each feasible Cycle count; never remove a whole count."""
    groups = defaultdict(list)
    by_layout = {}
    for spec, (regions, refill, samples) in profiles_by_layout.items():
        cycles = sum(d == "P" for d, _ in regions)
        e, work = (None, None) if a.layout_screen in ("none", "bound") else layout_proxy(
            regions, refill, samples, a.lengths, coalesce)
        row = dict(layout=spec, cycles=cycles, balance_e=e, work_proxy_ms=work,
                   selected=False, reason="rejected")
        by_layout[spec] = row
        groups[cycles].append(row)
    stats = {}
    for cycles, rows in sorted(groups.items()):
        if a.layout_screen in ("none", "bound"):
            for r in rows:
                r.update(selected=True, reason="unfiltered")
            stats[cycles] = dict(generated=len(rows), selected=len(rows), min_e=None,
                                 threshold=None, balance_retained=None, work_anchors=None)
            continue
        by_e = sorted(rows, key=lambda r: (r["balance_e"], r["work_proxy_ms"], r["layout"]))
        by_work = sorted(rows, key=lambda r: (r["work_proxy_ms"], r["layout"]))
        emin = by_e[0]["balance_e"]
        threshold = min(1.0, emin + a.balance_margin)
        count = min(a.balance_max, max(a.balance_min,
                    sum(r["balance_e"] <= threshold for r in rows)), len(rows))
        chosen = {r["layout"] for r in by_e[:count]}
        anchors = [r for r in by_work if r["layout"] not in chosen][:a.work_anchors]
        if a.layout_screen == "balance":
            for r in by_e[:count]:
                r.update(selected=True, reason="balance" if r["balance_e"] <= threshold else "balance_floor")
            for r in anchors:
                r.update(selected=True, reason="work_anchor")
        else:
            # Match the number of DAG-scored layouts per cycle, but select by
            # absolute work only. Budget derivation still computes E.
            for r in by_work[:count+len(anchors)]:
                r.update(selected=True, reason="work_only")
        stats[cycles] = dict(generated=len(rows), selected=count+len(anchors),
                             min_e=emin, threshold=threshold, balance_retained=count,
                             work_anchors=len(anchors))
    selected = [spec for spec, r in by_layout.items() if r["selected"]]
    return selected, list(by_layout.values()), stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, required=True, help="llama-dual-layout-plan executable")
    ap.add_argument("--profile-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bandwidth-mbps", type=float, required=True, help="Nominal shaping rate for provenance, not a synthetic speed")
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    ap.add_argument("--phone-min", type=int, default=8)
    ap.add_argument("--phone-max", type=int, default=16)
    ap.add_argument("--cycles-min", type=int, default=1)
    ap.add_argument("--cycles-max", type=int, default=6)
    ap.add_argument("--gpu-window-max", type=int, default=8)
    ap.add_argument("--extra-windows", type=int, default=1)
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--htp-mapping", choices=["legacy", "rpc"], default="legacy")
    ap.add_argument("--layout-screen", choices=["balance", "none", "work", "bound"], default="balance",
                    help="bound: exact per-Cycle pruning; none: exhaustive; balance/work: heuristic")
    ap.add_argument("--balance-margin", type=float, default=0.08)
    ap.add_argument("--balance-min", type=int, default=8, help="Minimum balance candidates per feasible Cycle count")
    ap.add_argument("--balance-max", type=int, default=64, help="Maximum balance candidates per feasible Cycle count")
    ap.add_argument("--work-anchors", type=int, default=2, help="Extra low-work outsiders per feasible Cycle count")
    a = ap.parse_args(argv)
    search_start = time.perf_counter()
    if (not 0 < a.bandwidth_mbps or not math.isfinite(a.bandwidth_mbps)
            or not 1 <= a.phone_min <= a.phone_max < a.layers
            or not 1 <= a.cycles_min <= a.cycles_max <= 16
            or not 1 <= a.sessions <= 16 or not 1 <= a.gpu_window_max <= 32
            or not 0 <= a.extra_windows <= 2 or not all(32 <= n <= 4096 for n in a.lengths)
            or len(set(a.lengths)) != len(a.lengths)
            or not 0 <= a.balance_margin <= 1 or not math.isfinite(a.balance_margin)
            or not 1 <= a.balance_min <= a.balance_max or a.work_anchors < 0):
        ap.error("Invalid search bounds")

    profiles = [read_profile(p) for p in a.profile_dirs]
    cfg, reference, widths, _, _ = profiles[0]
    first, last = reference[0][1], reference[-1][1]
    if len(profiles) < 2:
        ap.error("Use at least two live profiles of distinct layouts")
    known = [p[0]["layout"] for p in profiles]
    if len(set(known)) != len(known):
        ap.error("Profile layouts must be distinct")
    check = ("model", "exe", "threads", "coalesce_tail", "ip", "port")
    compute = defaultdict(lambda: defaultdict(list))
    refill = defaultdict(lambda: defaultdict(list))
    link = defaultdict(list)
    max_phone_total = max_phone_region = session_cap = max_gpu_depth = 0
    for cfg_i, regions, widths_i, values, _ in profiles:
        if (any(cfg_i[k] != cfg[k] for k in check)
                or widths_i != widths or sum(n for _, n in regions) != a.layers
                or (regions[0][1], regions[-1][1]) != (first, last)):
            raise ValueError("Profiles must use same model, binary, settings, endpoints and layer count")
        max_phone_total = max(max_phone_total, sum(n for d, n in regions if d == "P"))
        max_phone_region = max(max_phone_region, max(n for d, n in regions if d == "P"))
        session_cap = max(session_cap, max(session_loads(regions, a.sessions, a.htp_mapping)))
        for i, (d, n) in enumerate(regions):
            kind = role(regions, i)
            if kind == "G":
                max_gpu_depth = max(max_gpu_depth, n)
            for w in widths:
                compute[kind, w][n].append(values[w, i][0])
            if d == "G":
                refill[kind][n].append(statistics.mean(values[w, i][2] for w in widths))
        for w in widths:
            link[w].append(values[w, 0][1])
    if a.phone_max > max_phone_total or a.gpu_window_max > max_gpu_depth:
        ap.error(f"Search exceeds measured depth envelope: phone total <= {max_phone_total}, interior GPU <= {max_gpu_depth}")
    if len(compute["P", widths[0]]) < 3:
        ap.error("Need at least three distinct measured Phone region depths")
    if any(max(v) / min(v) > 1.35 for w, v in link.items() if w >= 128):
        print("WARNING: large measured link variation between profiles; check bandwidth consistency.", flush=True)
    link_ms = {w: statistics.median(v) for w, v in link.items()}
    layouts = generate(a, first, last, max_phone_region, session_cap, known + [REFERENCE])
    if not layouts:
        ap.error("No candidate within measured memory/region envelope")
    a.out.mkdir(parents=True, exist_ok=False)
    # Reuse the same interpolated values for the proxy and the DAG manifest.
    profiles_by_layout = {}
    for spec in layouts:
        regions = parse_layout(spec)
        refill_ms = [interpolate(refill[role(regions, i)], n)
                     for i, (d, n) in enumerate(regions) if d == "G"]
        samples = [(w, link_ms[w], [
            interpolate(compute[role(regions, i), w], n) for i, (_, n) in enumerate(regions)
        ]) for w in widths]
        profiles_by_layout[spec] = regions, refill_ms, samples
    prepare_ms = (time.perf_counter() - search_start)*1000
    start = time.perf_counter()
    selected, screening, cycle_counts = screen_layouts(a, profiles_by_layout, cfg["coalesce_tail"])
    screening_ms = (time.perf_counter() - start)*1000
    lines = [
        "DUAL_LAYOUT_PLAN_V1",
        f"{a.layers} {a.hidden} {int(cfg['coalesce_tail'])} {len(selected)} {len(widths)} {len(a.lengths)}",
        " ".join(map(str, a.lengths)),
    ]
    for spec in selected:
        _, refill_ms, samples = profiles_by_layout[spec]
        lines.append(spec)
        lines.append(" ".join(map(str, refill_ms)))
        for w, transfer, ts in samples:
            lines.append(" ".join(map(str, [w, transfer] + ts)))
    manifest = a.out / "layout-manifest.txt"
    manifest.write_text("\n".join(lines) + "\n", encoding="ascii")
    sources = []
    for directory, (c, _, _, _, sha) in zip(a.profile_dirs, profiles):
        sources.append(dict(directory=str(directory.resolve()), layout=c["layout"], sha256=sha))
    metadata = dict(nominal_bandwidth_mbps=a.bandwidth_mbps, lengths=a.lengths, sources=sources,
                    measured_link_ms=link_ms,
                    effective_link_mbps={w: w*a.hidden*4*8/link_ms[w]/1000 for w in widths},
                    measured_phone_max=max_phone_total, measured_phone_region_max=max_phone_region,
                    session_layer_cap=session_cap, htp_mapping=a.htp_mapping, sessions=a.sessions,
                    gpu_window_max=a.gpu_window_max, phone_min=a.phone_min, phone_max=a.phone_max,
                    cycles_min=a.cycles_min, cycles_max=a.cycles_max, extra_windows=a.extra_windows,
                    coalesce_tail=cfg["coalesce_tail"], candidates=len(layouts),
                    layout_screen=a.layout_screen, balance_margin=a.balance_margin,
                    balance_min=a.balance_min, balance_max=a.balance_max, work_anchors=a.work_anchors,
                    scored_candidates=len(selected), screening_by_cycle=cycle_counts,
                    method="Measured depth interpolation; optional per-Cycle workload screening; same Dual-llama DAG")
    print(f"Candidates: {len(layouts)}; representative token lengths: {a.lengths}", flush=True)
    print(f"Layout screen: {a.layout_screen}; manifest candidates {len(selected)}/{len(layouts)}; "
          f"screen_ms={screening_ms:.1f}", flush=True)
    start = time.perf_counter()
    predictions = a.out / "candidate-predictions.csv"
    with predictions.open("w", encoding="utf-8", newline="") as f:
        flags = {"bound": ["--bound"], "none": ["--exhaustive"]}.get(a.layout_screen, [])
        subprocess.run([str(a.exe.resolve()), str(manifest.resolve()), *flags], stdout=f, check=True)
    elapsed = (time.perf_counter() - start)*1000
    rows = defaultdict(list)
    with predictions.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if "pruned" not in r:
                raise RuntimeError("Rebuild llama-dual-layout-plan for DAG metrics")
            rows[r["layout"]].append(r)
    all_scores = [r for rs in rows.values() for r in rs]
    pruned = {}
    if a.layout_screen == "bound":
        for spec, rs in list(rows.items()):
            if len(rs) == 1 and rs[0].get("layout_bound_ms"):
                pruned[spec] = float(rs[0]["layout_bound_ms"])
                del rows[spec]
    if not rows or set(rows) | set(pruned) != set(selected):
        raise RuntimeError("Missing candidate scores")
    if pruned:
        for row in screening:
            if row["layout"] in pruned:
                row.update(selected=False, reason="pipeline_bound")
                cycle_counts[row["cycles"]]["selected"] -= 1
    with (a.out / "layout-screening.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(screening[0]))
        writer.writeheader()
        writer.writerows(screening)
    metadata.update(scored_candidates=len(rows), layout_pruned=len(pruned))
    (a.out / "planning-config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    summary = []
    for spec, rs in rows.items():
        if sorted(int(r["tokens"]) for r in rs) != sorted(a.lengths):
            raise RuntimeError(f"Missing prediction for {spec}")
        regions = parse_layout(spec)
        ms = [float(r["predicted_ms"]) for r in rs]
        if not all(math.isfinite(x) and x > 0 for x in ms):
            raise RuntimeError(f"Invalid prediction for {spec}")
        phone = sum(n for d, n in regions if d == "P")
        summary.append(dict(layout=spec, cycles=sum(d == "P" for d, _ in regions),
                            gpu_layers=a.layers-phone, phone_layers=phone,
                            gpu_windows=sum(d == "G" for d, _ in regions),
                            mean_predicted_ms=statistics.mean(ms),
                            predicted_mean_tps=statistics.mean(1000*int(r["tokens"])/float(r["predicted_ms"]) for r in rs),
                            mean_xg=statistics.mean(int(r["xg"]) for r in rs),
                            mean_xp=statistics.mean(int(r["xp"]) for r in rs)))
    summary.sort(key=lambda r: (r["mean_predicted_ms"], r["layout"]))
    with (a.out / "layout-ranking.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    best_by_cycle = {}
    for r in summary:
        best_by_cycle.setdefault(r["cycles"], r)
    for spec, bound in pruned.items():
        cycles = sum(d == "P" for d, _ in parse_layout(spec))
        if not bound > best_by_cycle[cycles]["mean_predicted_ms"]:
            raise RuntimeError(f"Invalid pruning certificate for {spec}")
    best = summary[0]
    search_ms = (time.perf_counter() - search_start)*1000
    decision = dict(best=best, best_by_cycle=best_by_cycle, candidates=len(layouts),
                    scored=len(summary), layout_screen=a.layout_screen,
                    screening_by_cycle=cycle_counts, prepare_ms=prepare_ms,
                    screening_ms=screening_ms, dag_ms=elapsed, search_ms=search_ms,
                    layout_pruned=len(pruned),
                    chunk_pruned=sum(int(r["pruned"]) for r in all_scores),
                    dag_chunk_evaluations=sum(int(r["tried"])-int(r["pruned"]) for r in all_scores),
                    note="Prediction only; validate selected layout with exact live profiling before the formal sweep.")
    (a.out / "layout-plan.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    for k, r in sorted(best_by_cycle.items()):
        print(f"Cycle {k}: {r['layout']}  G={r['gpu_layers']} P={r['phone_layers']}  "
              f"predicted_mean_ms={r['mean_predicted_ms']:.2f}")
    print(f"SELECTED {best['layout']}  cycles={best['cycles']}  G={best['gpu_layers']} P={best['phone_layers']} "
          f"predicted_mean_ms={best['mean_predicted_ms']:.2f} search_ms={search_ms:.1f} dag_ms={elapsed:.1f}")
    print(f"Saved {a.out / 'layout-plan.json'}; no formal requests were run.")


if __name__ == "__main__":
    main()
