#!/usr/bin/env python3
"""Summarize exact rank observations; Python standard library only."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
K = (1, 2, 4, 8, 16, 32, 64)

def load(paths):
    groups = defaultdict(dict)
    for path in paths:
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                for c in ("step","prompt_tokens","context_tokens","depth","total_layers","prefill_token_id","target_id","lens_top1","rank","is_eog"):
                    r[c] = int(r[c])
                if r.get("raw_final_top1") not in (None, ""): r["raw_final_top1"] = int(r["raw_final_top1"])
                key = (r["prompt_id"],r["step"],r["depth"])
                g = groups[r["model"]]
                if key in g: raise SystemExit(f"Duplicate observation: {r['model']} {key}")
                if not (1 <= r["depth"] <= r["total_layers"] and r["rank"] >= 1):
                    raise SystemExit(f"Invalid observation: {r}")
                g[key] = r
    if not groups: raise SystemExit("No observations.")
    return groups

def validate(g, name, allow_final_mismatch=False):
    positions = defaultdict(list)
    for (p,s,d),r in g.items(): positions[p,s].append(r)
    expected = None
    for pos,rs in positions.items():
        ds = frozenset(r["depth"] for r in rs)
        if expected is None: expected = ds
        if ds != expected or len({(r["target_id"],r["total_layers"],r["category"],r["prompt_tokens"],r["context_tokens"],r["prefill_token_id"],r["is_eog"]) for r in rs})!=1:
            raise SystemExit(f"Incomplete/inconsistent depths: {name} {pos}")
        last = [r for r in rs if r["depth"]==r["total_layers"]]
        if len(last)!=1:
            raise SystemExit(f"Missing final layer: {name} {pos}")
        r=last[0]
        # Server uses the actual sampled token, which may not be the raw greedy argmax.
        # Compare the two independently computed final argmax values instead.
        expected_top1=r.get("raw_final_top1",r["target_id"])
        # A rank/ID inconsistency is always a data error, even when allowing numerical argmax changes.
        if any((x["rank"]==1)!=(x["target_id"]==x["lens_top1"]) for x in rs):
            raise SystemExit(f"Rank/ID consistency failed: {name} {pos}")
        if r["lens_top1"]!=expected_top1 and not (allow_final_mismatch and isinstance(r.get("raw_final_top1"),int)):
            raise SystemExit(f"Final-layer control failed: {name} {pos}; inspect mismatch, then use --allow-final-mismatch for server data if appropriate.")
    steps = defaultdict(list)
    for p,s in positions: steps[p].append(s)
    for p,ss in steps.items():
        if sorted(ss)!=list(range(len(ss))): raise SystemExit(f"Missing generation steps: {name} {p}")
    return {pos:(rs[0]["prefill_token_id"],rs[0]["target_id"],rs[0]["prompt_tokens"],rs[0]["context_tokens"]) for pos,rs in positions.items()}

def percentile(xs,q): return xs[max(0,math.ceil(len(xs)*q)-1)]
def metrics(rs):
    ranks=sorted(r["rank"] for r in rs)
    per_prompt=defaultdict(list)
    for r in rs: per_prompt[r["prompt_id"]].append(r["rank"])
    out={"n_tokens":len(ranks),"n_prompts":len(per_prompt)}
    for k in K:
        out[f"hit_at_{k}"]=round(sum(x<=k for x in ranks)/len(ranks),6)
        out[f"macro_hit_at_{k}"]=round(statistics.mean(sum(x<=k for x in v)/len(v) for v in per_prompt.values()),6)
    out.update({f"rank_p{q}":percentile(ranks,q/100) for q in (50,90,95,99)})
    for q in (90,95,99):
        rank=percentile(ranks,q/100)
        out[f"min_tested_k_{q}"]=next((k for k in K if k>=rank),">64")
    out["mean_context_tokens"]=round(statistics.mean(r["context_tokens"] for r in rs),2)
    return out

def write(path, rows):
    if not rows: return
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("csv",nargs="+",type=Path);p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--baseline",nargs="+",type=Path,help="Baseline files, matching model tags")
    p.add_argument("--exclude-eog",action="store_true")
    p.add_argument("--allow-final-mismatch",action="store_true",help="Keep server samples with independently computed final argmax mismatch; report counts and preserve raw ranks. Structural checks remain strict.")
    a=p.parse_args(); groups=load(a.csv); base=load(a.baseline) if a.baseline else {}
    a.out_dir.mkdir(parents=True,exist_ok=True)
    coverage=[]; by_prompt=[]; checks=[]; mismatches=[]
    for name,g in sorted(groups.items()):
        target=validate(g,name,a.allow_final_mismatch)
        if a.baseline:
            if name not in base: raise SystemExit(f"Missing baseline for {name}")
            b=validate(base[name],name)
            diff=sum(target[k]!=b[k] for k in target.keys() & b.keys())
            missing=len(target.keys() ^ b.keys())
            print(f"{name}: baseline token mismatches={diff}, unmatched positions={missing}")
            if diff or missing: raise SystemExit("Baseline mismatch; do not interpret results until resolved.")
        final_rows=[r for r in g.values() if r["depth"]==r["total_layers"]]
        bad=[r for r in final_rows if r["lens_top1"]!=r.get("raw_final_top1",r["target_id"])]
        if bad:
            print(f"WARNING {name}: final argmax mismatches={len(bad)}/{len(final_rows)} ({len(bad)/len(final_rows):.3%}); all recorded ranks retained.")
            for r in bad:
                mismatches.append({k:r.get(k,"") for k in ("model","prompt_id","step","target_id","lens_top1","raw_final_top1","rank","final_check_max_abs")})
        checks.append({"model":name,"positions":len(target),"final_depth_hit_at_1":sum(r["rank"]==1 for r in final_rows)/len(final_rows),
                       "final_raw_argmax_agreement":1-len(bad)/len(final_rows),"final_raw_argmax_mismatches":len(bad),
                       "baseline_checked":bool(a.baseline),
                       "max_final_logit_abs_delta":max(float(r["final_check_max_abs"]) for r in g.values())})
        bucket=defaultdict(list); prompt_bucket=defaultdict(list)
        for r in g.values():
            if (a.exclude_eog and r["is_eog"]): continue
            d=r["depth"]; L=r["total_layers"]; c=r["category"]
            for cat in ("ALL",c): bucket[L,d,cat].append(r)
            prompt_bucket[L,d,c,r["prompt_id"]].append(r)
        for (L,d,c),rs in sorted(bucket.items()):
            coverage.append(dict(model=name,depth=d,total_layers=L,depth_fraction=round(d/L,6),category=c,**metrics(rs)))
        for (L,d,c,pid),rs in sorted(prompt_bucket.items()):
            by_prompt.append(dict(model=name,depth=d,total_layers=L,depth_fraction=round(d/L,6),category=c,prompt_id=pid,**metrics(rs)))
    write(a.out_dir/"coverage.csv",coverage);write(a.out_dir/"by_prompt.csv",by_prompt);write(a.out_dir/"checks.csv",checks);write(a.out_dir/"final_mismatches.csv",mismatches)
    print("Model | layers | N | hit@1 | hit@2 | hit@4 | hit@8 | hit@16 | hit@32 | hit@64 | P95 rank")
    for r in coverage:
        if r["category"]=="ALL":
            print(f"{r['model']} | {r['depth']}/{r['total_layers']} | {r['n_tokens']} | "+
                  " | ".join(f"{r[f'hit_at_{k}']:.1%}" for k in K)+f" | {r['rank_p95']}")
    print("Written:",a.out_dir)
if __name__=="__main__": main()
