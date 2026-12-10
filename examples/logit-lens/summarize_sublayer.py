#!/usr/bin/env python3
"""Summarize residual geometry at every Attention/FFN boundary and tail token ranks."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from summarize_similarity import METRICS, stats, write, percentile

K = (1, 2, 4, 8, 16, 32, 64)

def rank_stats(rs):
    ranks = [r["rank"] for r in rs]
    out = {"n_positions":len(rs),"n_prompts":len({r["prompt_id"] for r in rs}),"rank_p95":percentile(ranks,.95)}
    paired = [r for r in rs if r.get("prev_rank") is not None]
    for k in K:
        out[f"hit_at_{k}"] = sum(r<=k for r in ranks)/len(ranks)
        out[f"new_hit_at_{k}"] = sum(r["prev_rank"]>k>=r["rank"] for r in paired)/len(paired) if paired else ""
        out[f"lost_hit_at_{k}"] = sum(r["prev_rank"]<=k<r["rank"] for r in paired)/len(paired) if paired else ""
        out[f"delta_hit_at_{k}"] = out[f"new_hit_at_{k}"]-out[f"lost_hit_at_{k}"] if paired else ""
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, nargs="+")
    p.add_argument("--out-dir", type=Path, required=True)
    a=p.parse_args()
    positions=defaultdict(dict)
    for path in a.csv:
        with path.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                for k in ("layer","point","total_layers","step","prompt_tokens","context_tokens","target_id"):
                    r[k]=int(r[k])
                for m in METRICS:
                    r[m]=float(r[m])
                if any(not math.isfinite(r[m]) for m in METRICS) or any(not -1.000001<=r[m]<=1.000001 for m in ("cos_prev","cos_final","cos_prev_final")) or r["rel_update"]<0 or min(r["norm_prev"],r["norm_current"])<=0:
                    raise SystemExit(f"Invalid geometry: {r}")
                if r["layer"]!=(r["point"]+1)//2 or r["part"]!=("attn" if r["point"]%2 else "ffn"):
                    raise SystemExit(f"Unexpected sublayer identity: {r}")
                if r["rank"]:
                    for k in ("rank","lens_top1","raw_final_top1"): r[k]=int(r[k])
                    r["final_check_max_abs"]=float(r["final_check_max_abs"])
                    if r["rank"]<1 or ((r["rank"]==1)!=(r["target_id"]==r["lens_top1"])) or not math.isfinite(r["final_check_max_abs"]):
                        raise SystemExit(f"Invalid rank: {r}")
                else: r["rank"]=None
                key=(r["model"],r["prompt_id"],r["step"])
                if r["point"] in positions[key]: raise SystemExit(f"Duplicate point: {key}")
                positions[key][r["point"]]=r
    if not positions: raise SystemExit("No decode observations.")
    buckets, rank_buckets, steps, controls = defaultdict(list),defaultdict(list),defaultdict(list),defaultdict(list)
    mismatch_rows=[]
    for key, rows in positions.items():
        name,pid,step=key
        L=rows.get(1,{}).get("total_layers",0)
        M=2*L
        first=max(1,2*(L-min(8,L)))
        if L<=0 or set(rows)!=set(range(1,M+1)):
            raise SystemExit(f"Missing sublayers: {key}")
        if len({(r["total_layers"],r["category"],r["prompt_tokens"],r["context_tokens"],r["target_id"]) for r in rows.values()})!=1:
            raise SystemExit(f"Inconsistent metadata: {key}")
        if {i for i,r in rows.items() if r["rank"] is not None} != set(range(first,M+1)):
            raise SystemExit(f"Incomplete tail predictions: {key}")
        if abs(rows[M]["cos_final"]-1)>1e-5: raise SystemExit(f"Final self similarity failed: {key}")
        steps[name,pid].append(step)
        final=rows[M]
        controls[name,L].append(final)
        if final["lens_top1"]!=final["raw_final_top1"]:
            mismatch_rows.append({k:final[k] for k in ("model","prompt_id","step","target_id","lens_top1","raw_final_top1","rank","final_check_max_abs")})
        for i,r in rows.items():
            if abs(r["cos_final"]-r["cos_prev_final"]-r["delta_cos_final"])>3e-6 or (i>1 and abs(r["cos_prev_final"]-rows[i-1]["cos_final"])>3e-6):
                raise SystemExit(f"Geometry inconsistency: {key} {i}")
            if i>first: r["prev_rank"]=rows[i-1]["rank"]
            for cat in ("ALL",r["category"]):
                k=(name,L,i,cat)
                buckets[k].append(r)
                if r["rank"] is not None: rank_buckets[k].append(r)
    for k,ss in steps.items():
        if sorted(ss)!=list(range(len(ss))): raise SystemExit(f"Missing generation steps: {k}")
    def meta(k):
        name,L,i,cat=k
        return dict(model=name,total_layers=L,layer=(i+1)//2,part="attn" if i%2 else "ffn",point=i,category=cat)
    geometry=[dict(**meta(k),**stats(rs)) for k,rs in sorted(buckets.items())]
    ranks=[dict(**meta(k),**rank_stats(rs)) for k,rs in sorted(rank_buckets.items())]
    checks=[]
    for (name,L),rs in sorted(controls.items()):
        bad=sum(r["lens_top1"]!=r["raw_final_top1"] for r in rs)
        checks.append(dict(model=name,total_layers=L,n_positions=len(rs),n_prompts=len({r["prompt_id"] for r in rs}),
                           final_self_similarity_pass=True,final_argmax_mismatches=bad,
                           final_raw_argmax_agreement=1-bad/len(rs),max_final_logit_abs_delta=max(r["final_check_max_abs"] for r in rs)))
        if bad: print(f"WARNING {name}: final raw argmax mismatch {bad}/{len(rs)}; original sampled token and ranks retained.")
    a.out_dir.mkdir(parents=True,exist_ok=True)
    write(a.out_dir/"by_sublayer.csv",geometry)
    write(a.out_dir/"rank_by_sublayer.csv",ranks)
    write(a.out_dir/"checks.csv",checks)
    write(a.out_dir/"final_mismatches.csv",mismatch_rows)
    print("Tail sublayer geometry + rank coverage (means over positions)")
    print("Model | layer part | N | cos(prev) | cos(final) | delta cos(final) | relative update | hit@1 | hit@2 | hit@4 | hit@8 | hit@16 | hit@32 | hit@64")
    lookup={(r["model"],r["total_layers"],r["point"],r["category"]):r for r in geometry}
    for r in ranks:
        if r["category"]!="ALL": continue
        g=lookup[r["model"],r["total_layers"],r["point"],r["category"]]
        print(f"{r['model']} | {r['layer']}/{r['total_layers']} {r['part']} | {r['n_positions']} | {g['cos_prev_mean']:.5f} | {g['cos_final_mean']:.5f} | {g['delta_cos_final_mean']:+.5f} | {g['rel_update_mean']:.5f} | "+
              " | ".join(f"{r[f'hit_at_{k}']:.1%}" for k in K))
    print("Written:",a.out_dir)

if __name__=="__main__": main()
