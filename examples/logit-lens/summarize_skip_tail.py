#!/usr/bin/env python3
"""Compare direct, FFN-only, attention-only and full-tail Qwen3 predictions."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from summarize_similarity import write, percentile

K = (1, 2, 4, 8, 16, 32, 64)
PATHS = ("direct", "tail_ffn", "tail_attn", "tail_full")
MIXED_PATHS = {4: "tail_attn2_full2", 6: "tail_attn4_full2", 8: "tail_attn6_full2"}
LEGACY_PATHS = ("direct", "tail_ffn", "tail_full")

def depths(L, tail):
    points = [L//2-2,5*L//8,3*L//4,13*L//16,7*L//8,15*L//16,L-tail]
    if tail == 8:
        points.extend((9*L//16,11*L//16))
    return sorted(set(min(d,L-tail) for d in points))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, nargs="+")
    p.add_argument("--out-dir", type=Path, required=True)
    a=p.parse_args()
    positions=defaultdict(dict)
    for fn in a.csv:
        with fn.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                for k in ("depth","total_layers","step","rank","target_id","lens_top1","raw_final_top1","prompt_tokens","context_tokens"):
                    r[k]=int(r[k])
                r["legacy"] = "tail_layers" not in r
                r["tail_layers"] = int(r.get("tail_layers",2))
                if r["tail_layers"] not in (2,3,4,6,8):
                    raise SystemExit(f"Unsupported tail length: {r}")
                r["tail_mixed"] = int(r.get("tail_mixed", 0))
                if r["tail_mixed"] not in (0,1) or (r["tail_mixed"] and (r["legacy"] or r["tail_layers"] not in MIXED_PATHS)):
                    raise SystemExit(f"Invalid mixed tail configuration: {r}")
                if r["rank"]<1 or (r["rank"]==1)!=(r["target_id"]==r["lens_top1"]):
                    raise SystemExit(f"Invalid rank: {r}")
                control = r["path"]=="true_final" or (r["path"]=="tail_full" and r["depth"]==r["total_layers"]-r["tail_layers"])
                for k in ("control_max_abs","control_vs_batched_abs"):
                    if control:
                        r[k]=float(r[k])
                        if not math.isfinite(r[k]) or r[k]<0:
                            raise SystemExit(f"Invalid control: {r}")
                    elif r[k]:
                        raise SystemExit(f"Unexpected control: {r}")
                key=(r["model"],r["tail_layers"],r["prompt_id"],r["step"])
                point=(r["depth"],r["path"])
                if point in positions[key]: raise SystemExit(f"Duplicate point: {key} {point}")
                positions[key][point]=r
    if not positions: raise SystemExit("No Decode observations.")
    buckets=defaultdict(list)
    steps=defaultdict(list)
    controls=defaultdict(list)
    for (model,tail,pid,step),rows in positions.items():
        first=next(iter(rows.values()))
        L=first["total_layers"]
        paths=LEGACY_PATHS if first["legacy"] else PATHS
        if first["tail_mixed"]:
            paths=(*paths,MIXED_PATHS[tail])
        expected={(d,path) for d in depths(L,tail) for path in paths}|{(L,"true_final")}
        if L<16 or set(rows)!=expected:
            raise SystemExit(f"Incomplete or invalid paths: {model} {pid} {step}")
        if len({(r["total_layers"],r["tail_layers"],r["legacy"],r["tail_mixed"],r["category"],r["prompt_tokens"],r["context_tokens"],r["target_id"],r["raw_final_top1"]) for r in rows.values()})!=1:
            raise SystemExit(f"Metadata inconsistent: {model} {pid} {step}")
        steps[model,tail,pid].append(step)
        final=rows[L,"true_final"]
        for (d,path),r in rows.items():
            cats=["ALL",r["category"]]
            if pid.endswith("_01"):
                cats.append("FIRST_PER_GROUP")
            for cat in cats:
                buckets[model,L,tail,d,path,cat].append((r,rows.get((d,"direct"),r)))
            if (d,path) in ((L-tail,"tail_full"),(L,"true_final")):
                controls[model,L,tail,d,path].append((r,final))
    for key,ss in steps.items():
        if sorted(ss)!=list(range(len(ss))): raise SystemExit(f"Missing steps: {key}")
    checks=[]
    for (model,L,tail,d,path),pairs in sorted(controls.items()):
        n=len(pairs)
        checks.append(dict(model=model,total_layers=L,tail_layers=tail,depth=d,path=path,n_positions=n,
            raw_argmax_mismatches=sum(r["lens_top1"]!=r["raw_final_top1"] for r,_ in pairs),
            batched_final_argmax_mismatches=sum(r["lens_top1"]!=f["lens_top1"] for r,f in pairs),
            max_abs_vs_raw=max(r["control_max_abs"] for r,_ in pairs),
            max_abs_vs_batched=max(r["control_vs_batched_abs"] for r,_ in pairs)))
    print("Numerical controls (no skipped blocks / original final state):")
    for r in checks:
        print(f"{r['model']} {r['depth']}/{r['total_layers']} tail={r['tail_layers']} {r['path']}: raw argmax mismatches={r['raw_argmax_mismatches']}/{r['n_positions']}; batched final mismatches={r['batched_final_argmax_mismatches']}/{r['n_positions']}; max |logit delta| vs raw={r['max_abs_vs_raw']:.6g}, vs batched={r['max_abs_vs_batched']:.6g}")
        if r["batched_final_argmax_mismatches"]:
            print("WARNING: inspect no-skip control before interpreting earlier depths.")
    result=[]
    order={path:i for i,path in enumerate((*PATHS,*MIXED_PATHS.values(),"true_final"))}
    for (model,L,tail,d,path,cat),pairs in sorted(buckets.items(),key=lambda item:(*item[0][:4],order[item[0][4]],item[0][5])):
        n=len(pairs)
        ranks=[r["rank"] for r,_ in pairs]
        row=dict(model=model,total_layers=L,tail_layers=tail,depth=d,path=path,category=cat,n_positions=n,n_prompts=len({r["prompt_id"] for r,_ in pairs}),rank_p95=percentile(ranks,.95))
        for k in K:
            row[f"hit_at_{k}"]=sum(rank<=k for rank in ranks)/n
            row[f"new_hit_at_{k}"]=sum(b["rank"]>k>=r["rank"] for r,b in pairs)/n
            row[f"lost_hit_at_{k}"]=sum(b["rank"]<=k<r["rank"] for r,b in pairs)/n
            row[f"delta_hit_at_{k}"]=row[f"new_hit_at_{k}"]-row[f"lost_hit_at_{k}"]
        result.append(row)
    a.out_dir.mkdir(parents=True,exist_ok=True)
    write(a.out_dir/"by_depth_path.csv",result)
    write(a.out_dir/"checks.csv",checks)
    print("Model | depth | tail layers | path | N | hit@1 | hit@2 | hit@4 | hit@8 | hit@16 | hit@32 | hit@64 | P95 rank")
    for r in result:
        if r["category"]!="ALL": continue
        print(f"{r['model']} | {r['depth']}/{r['total_layers']} | {r['tail_layers']} | {r['path']} | {r['n_positions']} | "+" | ".join(f"{r[f'hit_at_{k}']:.1%}" for k in K)+f" | {r['rank_p95']}")
    print("Written:",a.out_dir)

if __name__ == "__main__": main()
