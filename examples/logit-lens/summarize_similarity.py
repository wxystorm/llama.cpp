#!/usr/bin/env python3
"""Summarize per-token residual-stream geometry by Transformer block."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = ("cos_prev", "cos_final", "cos_prev_final", "delta_cos_final", "rel_update", "norm_prev", "norm_current")

def percentile(xs, q):
    xs = sorted(xs)
    return xs[max(0, math.ceil(len(xs) * q) - 1)]

def stats(rows):
    out = {"n_positions": len(rows), "n_prompts": len({r["prompt_id"] for r in rows})}
    for m in METRICS:
        xs = [r[m] for r in rows]
        out[m + "_mean"] = statistics.mean(xs)
        out[m + "_p05"] = percentile(xs, .05)
        out[m + "_p50"] = percentile(xs, .50)
        out[m + "_p95"] = percentile(xs, .95)
    return out

def write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, nargs="+")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    positions = defaultdict(dict)
    for path in a.csv:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                for k in ("layer", "total_layers", "step", "prompt_tokens", "context_tokens"):
                    r[k] = int(r[k])
                for k in METRICS:
                    r[k] = float(r[k])
                if any(not math.isfinite(r[k]) for k in METRICS):
                    raise SystemExit(f"Nonfinite metric: {r}")
                if any(not -1.000001 <= r[k] <= 1.000001 for k in ("cos_prev", "cos_final", "cos_prev_final")) or r["rel_update"] < 0 or min(r["norm_prev"], r["norm_current"]) <= 0:
                    raise SystemExit(f"Invalid metric: {r}")
                key = (r["model"], r["prompt_id"], r["step"])
                if r["layer"] in positions[key]:
                    raise SystemExit(f"Duplicate layer: {key} {r['layer']}")
                positions[key][r["layer"]] = r
    if not positions:
        raise SystemExit("No decode observations.")
    layers, prompts, model_positions, steps = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for key, by_layer in positions.items():
        model, pid, step = key
        L = by_layer.get(1, {}).get("total_layers", 0)
        if set(by_layer) != set(range(1, L+1)) or L <= 0:
            raise SystemExit(f"Incomplete layers: {key}")
        if len({(r["total_layers"],r["category"],r["prompt_tokens"],r["context_tokens"]) for r in by_layer.values()}) != 1:
            raise SystemExit(f"Inconsistent metadata: {key}")
        if abs(by_layer[L]["cos_final"] - 1.0) > 1e-5:
            raise SystemExit(f"Final layer self-similarity failed: {key}")
        model_positions[model,L].append(key)
        steps[model,pid].append(step)
        for i, r in by_layer.items():
            if abs(r["cos_final"] - r["cos_prev_final"] - r["delta_cos_final"]) > 3e-6:
                raise SystemExit(f"Cosine increment inconsistency: {key} {i}")
            if i > 1 and abs(r["cos_prev_final"] - by_layer[i-1]["cos_final"]) > 3e-6:
                raise SystemExit(f"Adjacent hidden-state inconsistency: {key} {i}")
            for c in ("ALL", r["category"]):
                layers[model,L,i,c].append(r)
            prompts[model,L,i,r["category"],pid].append(r)
    for k, ss in steps.items():
        if sorted(ss) != list(range(len(ss))):
            raise SystemExit(f"Missing decode positions: {k}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    by_layer = [dict(model=m,total_layers=L,layer=i,depth_fraction=i/L,category=c,**stats(rs))
                for (m,L,i,c),rs in sorted(layers.items())]
    by_prompt = [dict(model=m,total_layers=L,layer=i,depth_fraction=i/L,category=c,prompt_id=pid,**stats(rs))
                for (m,L,i,c,pid),rs in sorted(prompts.items())]
    checks = [dict(model=m,total_layers=L,n_positions=len(keys),n_prompts=len({k[1] for k in keys}),final_self_similarity_pass=True)
              for (m,L),keys in sorted(model_positions.items())]
    write(a.out_dir/"by_layer.csv",by_layer)
    write(a.out_dir/"by_prompt.csv",by_prompt)
    write(a.out_dir/"checks.csv",checks)
    print("Model | layer | N | cos(prev) | cos(final) | delta cos(final) | rel-update | norm")
    for r in by_layer:
        if r["category"] == "ALL":
            print(f"{r['model']} | {r['layer']}/{r['total_layers']} | {r['n_positions']} | "
                  f"{r['cos_prev_mean']:.5f} | {r['cos_final_mean']:.5f} | "
                  f"{r['delta_cos_final_mean']:+.5f} | {r['rel_update_mean']:.5f} | {r['norm_current_mean']:.3f}")
    print("Written:", a.out_dir)

if __name__ == "__main__":
    main()
