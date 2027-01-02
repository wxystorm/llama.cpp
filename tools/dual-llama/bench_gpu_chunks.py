"""Measure GPU or HTP region latency vs chunk width with fixed prior KV lengths."""
import argparse
import csv
import json
import os
import statistics as stats
import subprocess
from pathlib import Path

from chunk_policy import ADAPTIVE_WIDTHS

ANCHORS = (16, 24, 32, 64, 96, 128, 192, 256, 320)
WIDTHS = sorted(set(ANCHORS) | set(range(32, 257, 8)) |
                {33, 63, 65, 79, 87, 95, 97, 112, 127, 129, 131, 143, 157, 174, 191, 193, 255, 257, 261})


def fit(xs, ys):
    x0, y0 = stats.mean(xs), stats.mean(ys)
    slope = sum((x-x0)*(y-y0) for x, y in zip(xs, ys)) / sum((x-x0)**2 for x in xs)
    intercept = y0 - slope*x0
    residuals = [y-(intercept+slope*x) for x, y in zip(xs, ys)]
    sst = sum((y-y0)**2 for y in ys)
    return intercept, slope, 1-sum(r*r for r in residuals)/sst if sst else None


def analyze(prefix, samples):
    xs = sorted(samples)
    times = {x: stats.median(samples[x]) for x in xs}
    alpha, beta, r2 = fit(xs, list(times.values()))
    anchors = sorted(set(xs).intersection(ANCHORS))
    dense = sorted(set(xs).intersection(ADAPTIVE_WIDTHS))
    def interpolate(x, grid):
        if x in grid or not grid or not grid[0] < x < grid[-1]:
            return None
        lo = max(w for w in grid if w < x)
        hi = min(w for w in grid if w > x)
        return times[lo] + (times[hi]-times[lo])*(x-lo)/(hi-lo)

    rows = []
    for x, t in times.items():
        linear = alpha + beta*x
        row = dict(kv=prefix, width=x, median_ms=t, ms_per_token=t/x,
                   mad_ms=stats.median(abs(v-t) for v in samples[x]),
                   fit_ms=linear, residual_ms=t-linear, error_pct=100*(t-linear)/t,
                   anchor=int(x in anchors), interp_ms=None, interp_error_pct=None)
        est = interpolate(x, anchors)
        if est is not None:
            row.update(interp_ms=est, interp_error_pct=100*(t-est)/t)
        est = interpolate(x, dense)
        row.update(adaptive_interp_ms=est, adaptive_interp_error_pct=None if est is None else 100*(t-est)/t)
        rows.append(row)
    worst = max(rows, key=lambda r: abs(r["error_pct"]))
    held = [r for r in rows if r["interp_ms"] is not None]
    model = dict(kv=prefix, alpha_ms=alpha, beta_ms_per_token=beta, r2=r2,
                 mape_pct=stats.mean(abs(r["error_pct"]) for r in rows),
                 worst_width=worst["width"], max_abs_error_pct=abs(worst["error_pct"]),
                 tested_anchors=anchors, held_out=len(held))
    if held:
        bad = max(held, key=lambda r: abs(r["interp_error_pct"]))
        model.update(interp_mape_pct=stats.mean(abs(r["interp_error_pct"]) for r in held),
                     interp_worst_width=bad["width"], interp_max_abs_error_pct=abs(bad["interp_error_pct"]))
    common = [r for r in held if r["adaptive_interp_ms"] is not None]
    model.update(adaptive_anchors=dense, common_held_out=len(common))
    if common:
        model.update(common_legacy_mape_pct=stats.mean(abs(r["interp_error_pct"]) for r in common),
                     common_adaptive_mape_pct=stats.mean(abs(r["adaptive_interp_error_pct"]) for r in common),
                     common_legacy_max_error_pct=max(abs(r["interp_error_pct"]) for r in common),
                     common_adaptive_max_error_pct=max(abs(r["adaptive_interp_error_pct"]) for r in common))
    return rows, model


def plot(groups, backend="cuda"):
    # One panel per context; the bottom axis shows signed prediction errors.
    parts = [f'<meta charset="utf-8"><title>{backend.upper()} chunk benchmark</title>',
             '<body style="font:15px system-ui;color:#162538;max-width:980px;margin:30px auto">',
             f'<h1>{backend.upper()} chunk latency</h1><p>Blue: measured medians / orange: affine fit / green: held-out interpolation errors. '
             'Positive errors indicate underprediction. Hover for individual samples.</p>']
    for rows, m in groups:
        parts.append(f'<h2>Prior KV: {m["kv"]} tokens</h2><p>t = {m["alpha_ms"]:.5f} + '
                     f'{m["beta_ms_per_token"]:.6f} x ms &nbsp; R² = {m["r2"]} &nbsp; MAPE = {m["mape_pct"]:.2f}%</p>')
        if m["common_held_out"]:
            parts.append(f'<p>Common held-out widths: {m["common_held_out"]}. Legacy interpolation MAPE '
                         f'{m["common_legacy_mape_pct"]:.2f}% / adaptive-grid MAPE '
                         f'{m["common_adaptive_mape_pct"]:.2f}%.</p>')
        parts.append('<svg viewBox="0 0 960 460" width="100%" font-size="12" fill="#334155">')
        xmax = rows[-1]["width"]
        ymax = max(max(r["median_ms"], r["fit_ms"]) for r in rows)*1.05
        emax = max(1, max(max(abs(r["error_pct"]), abs(r["interp_error_pct"] or 0)) for r in rows))
        for i in range(6):
            y = 240-42*i
            parts.append(f'<path d="M62 {y}H930" stroke="#dae1e7"/><text x="3" y="{y+4}">{ymax*i/5:.3f}</text>')
        parts.append('<text x="62" y="17">Region latency (ms)</text><text x="62" y="274">Error (% of measured latency)</text>')
        for i in (-1, 0, 1):
            y = 350-60*i
            parts.append(f'<path d="M62 {y}H930" stroke="#bac7d3"/><text x="3" y="{y+4}">{i*emax:.1f}</text>')
        for i in range(9):
            x = 62+868*i/8
            parts.append(f'<text x="{x}" y="432" text-anchor="middle">{xmax*i/8:g}</text>')
        parts.append('<text x="496" y="454" text-anchor="middle">Chunk width (tokens)</text>')
        for key, color in (("fit_ms", "#d97706"), ("median_ms", "#1261ab"),
                           ("error_pct", "#1261ab"), ("interp_error_pct", "#00835e")):
            points = []
            for r in rows:
                v = r[key]
                if v is None:
                    continue
                x = 62+868*r["width"]/xmax
                y = 350-60*v/emax if key.endswith("pct") else 240-210*v/ymax
                points.append(f"{x},{y}")
                parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>'
                             f'{r["width"]} tokens, {key}: {v:.5f}</title></circle>')
            if key != "interp_error_pct":
                parts.append(f'<polyline points="{" ".join(points)}" stroke="{color}" stroke-width="1.5" fill="none"/>')
        parts.append('</svg>')
    return "".join(parts) + "</body>"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=("cuda", "htp"), default="cuda")
    p.add_argument("--sessions", type=int, default=4, help="HTP session pool size")
    p.add_argument("--htp-mapping", choices=("legacy", "rpc"), default="legacy")
    p.add_argument("--begin", type=int, default=8)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2, help="Warmups per width and KV in each pass")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--kv", nargs="+", type=int, default=[0, 512])
    p.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    a = p.parse_args(argv)
    if not a.exe.is_file() or not a.model.is_file():
        p.error("Missing executable or model")
    if not (1 <= a.begin and 1 <= a.layers and a.begin+a.layers <= 1024 and 1 <= a.threads <= 256
            and 1 <= a.warmup <= 100 and 3 <= a.repeats <= 1000 and min(a.widths) > 0
            and 1 <= a.sessions <= 16
            and len(set(a.widths)) == len(a.widths) >= 3 and len(set(a.kv)) == len(a.kv)
            and min(a.kv) >= 0 and max(a.kv)+max(a.widths) <= 2048):
        p.error("Check region, repetitions, unique widths and KV lengths (KV + width <= 2048)")
    a.out.mkdir(parents=True, exist_ok=False)
    cmd = [str(a.exe.resolve()), "htp-chunk-bench" if a.backend == "htp" else "gpu-chunk-bench",
           str(a.model.resolve()), str(a.begin), str(a.layers), str(a.threads), str(a.warmup), str(a.repeats)]
    env = dict(os.environ)
    if a.backend == "htp":
        cmd.append(str(a.sessions))
        env.update(GGML_HEXAGON_NDEV=str(a.sessions), LLAMA_DUAL_HTP_MAPPING=a.htp_mapping)
    cmd += [",".join(map(str, a.kv)), *map(str, a.widths)]
    (a.out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2), encoding="utf-8")
    data = {k: {x: {} for x in a.widths} for k in a.kv}
    with (a.out / "samples.csv").open("w", newline="") as raw, (a.out / "bench.log").open("wb") as log:
        writer = csv.writer(raw)
        writer.writerow(["kv", "width", "repeat", "ms"])
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, env=env) as proc:
            try:
                for line in proc.stdout:
                    if not line.startswith(b"CHUNK_SAMPLE "):
                        log.write(line)
                        continue
                    k, x, rep, us = map(int, line.split()[1:])
                    group = data[k][x]
                    if us <= 0 or rep in group or not 0 <= rep < a.repeats:
                        raise ValueError("Invalid or duplicate sample")
                    group[rep] = us/1000
                    writer.writerow([k, x, rep, us/1000])
                    if len(group) == a.repeats:
                        raw.flush()
                        print(f"KV={k} width={x} median={stats.median(group.values()):.4f} ms", flush=True)
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                raise
        if proc.returncode or any(len(g) != a.repeats for d in data.values() for g in d.values()):
            raise RuntimeError(f"Failed or incomplete chunk benchmark. See {a.out / 'bench.log'}")
    groups = [analyze(k, {x: list(v.values()) for x, v in d.items()}) for k, d in data.items()]
    with (a.out / "widths.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(groups[0][0][0]))
        writer.writeheader()
        for rows, model in groups:
            writer.writerows(rows)
            print(json.dumps(model))
    (a.out / "fit.json").write_text(json.dumps([m for _, m in groups], indent=2), encoding="utf-8")
    (a.out / "report.html").write_text(plot(groups, a.backend), encoding="utf-8")
    print(f"Saved {a.out / 'report.html'}")


if __name__ == "__main__":
    main()
