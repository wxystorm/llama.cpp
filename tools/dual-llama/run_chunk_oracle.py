"""Offline integer oracle for one fixed alternating G/P layout; no phone/GPU calls."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path
from chunk_policy import ADAPTIVE_WIDTHS

REFERENCE = "G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8"
POLICIES = ("adaptive_mixed", "integer_homogeneous", "integer_heterogeneous")


def parse_layout(spec):
    if not re.fullmatch(r"G[1-9][0-9]*(?:,P[1-9][0-9]*,G[1-9][0-9]*)+", spec):
        raise ValueError("Expected strictly alternating G,P,...,G layout")
    return [(r[0], int(r[1:])) for r in spec.split(",")]


def synthetic_profile(regions):
    """Deliberately invented deterministic costs for tests, NOT measured data."""
    rows = []
    for w in ADAPTIVE_WIDTHS:
        for r, (d, layers) in enumerate(regions):
            if d == "G":
                service = (2.2 + .16*w + (6.5 if 128 < w <= 160 else 0)
                           + (5.0 if 256 < w else 0)) * layers/4
            else:
                service = (3.5 + .29*w + (4.2 if 96 < w <= 112 else 0)
                           + (3.5 if 192 < w <= 224 else 0)) * layers/4
            service *= 1 + .025*(r % 4)
            rows.append(dict(region=r, width=w, chunks=4, compute_ms=service,
                             link_ms=.8+.19*w, refill_ms=(140+16*layers if d=="G" else 0)))
    rows.append(dict(samples=len(ADAPTIVE_WIDTHS), synthetic=True))
    return ("\n".join(json.dumps(x) for x in rows)+"\n").encode()


def parse_profile(raw, regions):
    values, completed = {}, []
    synthetic = False
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "region" not in row:
            completed.append(int(row["samples"]))
            synthetic = synthetic or row.get("synthetic") is True
            continue
        w, r = int(row["width"]), int(row["region"])
        key = w, r
        t = tuple(float(row[k]) for k in ("compute_ms", "link_ms", "refill_ms"))
        if (key in values or w not in ADAPTIVE_WIDTHS or not 0 <= r < len(regions)
                or not all(math.isfinite(x) for x in t) or min(t[:2]) <= 0 or t[2] < 0):
            raise ValueError(f"Invalid or duplicate profile sample {key}")
        if regions[r][0] == "G" and t[2] <= 0:
            raise ValueError(f"Missing required GPU refill {key}")
        values[key] = t
    if completed != [len(ADAPTIVE_WIDTHS)] or len(values) != len(ADAPTIVE_WIDTHS)*len(regions):
        raise ValueError("Need one complete dense 22-point calibration for this exact layout; do not use sparse/concatenated data")
    for w in ADAPTIVE_WIDTHS:
        if len({values[w,r][1] for r in range(len(regions))}) != 1:
            raise ValueError(f"Inconsistent link profile at width {w}")
    # Same mean refill over widths used by run_all50.prepare_profile_replay.
    refills = [sum(values[w,r][2] for w in ADAPTIVE_WIDTHS)/len(ADAPTIVE_WIDTHS)
               for r,(d,_) in enumerate(regions) if d=="G"]
    return values, refills, synthetic


def make_manifest(layout, hidden, lengths, raw):
    regions = parse_layout(layout)
    values, refills, synthetic = parse_profile(raw,regions)
    records = ["DUAL_CHUNK_ORACLE_V1",
               f"{sum(n for _,n in regions)} {hidden} {len(ADAPTIVE_WIDTHS)} {len(lengths)}",
               layout, " ".join(map(str,refills))]
    for w in ADAPTIVE_WIDTHS:
        records.append(" ".join(map(str,[w,values[w,0][1],*[values[w,r][0] for r in range(len(regions))]])))
    records.append(" ".join(map(str,lengths)))
    return "\n".join(records)+"\n", synthetic


def check_config(profile, layout):
    """If source calibration retained its config, reject a mismatched layout."""
    config = profile.parent/"run-config.json"
    if not config.exists():
        return "No companion run-config.json; exact layout and measurement provenance supplied by caller."
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))["config"]
    expected = dict(layout=layout, adaptive_chunks=True, planner=True,
                    planner_ablation="full", runtime_ablation="full", banks=2, backend="cuda")
    for k,v in expected.items():
        if cfg.get(k)!=v:
            raise ValueError(f"Profile config mismatch: {k}={cfg.get(k)!r} expected {v!r}")
    if cfg.get("profiles") and profile.name=="profile.jsonl":
        raise ValueError("That run calibrated as warmup but replayed a different profile; choose its planning-profile-*.jsonl instead")
    return "Companion run-config.json confirms layout and Full adaptive two-bank CUDA settings."


def augment(rows, kind):
    groups = {}
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError("Scorer CSV header/value mismatch")
        n=int(row["tokens"]); policy=row["policy"]
        if policy not in POLICIES or policy in groups.setdefault(n,{}):
            raise ValueError("Unexpected scorer result row")
        groups[n][policy]=row
    output=[]
    for n, items in groups.items():
        if set(items) != set(POLICIES):
            raise ValueError(f"Missing result for N={n}")
        full=items["integer_heterogeneous"]
        lower=float(full["certificate_lower_ms"]); upper=float(full["predicted_ms"])
        for policy in POLICIES:
            row=items[policy]
            p=float(row["predicted_ms"])
            if p < upper-1e-6*max(1,upper):
                raise ValueError("Oracle incumbent worse than supplied policy")
            lo=max(0.,p/upper-1); hi=max(0.,p/lower-1)
            row.update(profile_kind=kind,
                       regret_lower_pct=f"{100*lo:.10g}",regret_upper_pct=f"{100*hi:.10g}",
                       exact_predicted_regret_pct=f"{100*lo:.10g}" if int(full["unvisited"])==0 else "",
                       oracle_full_exact=str(int(full["unvisited"])==0).lower())
            output.append(row)
    return output


def parse_requests_log(path):
    """Match CYCLE_SELECT and sweep rows by request index (including duplicate N)."""
    selected, seen = {}, {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "CYCLE_SELECT " in line:
            fields = dict(re.findall(r"(\w+)=([^\s]+)",line))
            i = int(fields["index"])
            if i in selected: raise ValueError("Duplicate CYCLE_SELECT request index")
            selected[i] = dict(tokens=int(fields["tokens"]), xg=int(fields["xg"]),
                               xp=int(fields["xp"]), predicted_ms=float(fields["predicted_ms"]),
                               planner_ms=float(fields["planner_ms"]), tried=int(fields["tried"]))
        m=re.search(r"\[(\d+)/(\d+)\]\s+(\S+)\s+n=(\d+)\s+XG=(\d+)\s+XP=(\d+)\s+([\d.]+)\s+tok/s",line)
        if m:
            i,total,prompt,n,g,p,tps=m.groups()
            i=int(i)
            if i in seen: raise ValueError("Duplicate sweep request index")
            seen[i]=dict(prompt=prompt, tokens=int(n), xg=int(g), xp=int(p),
                         reported_tps=float(tps), total=int(total))
    if (not selected or set(selected)!=set(seen) or sorted(selected)!=list(range(1,len(selected)+1))
            or any(r["total"]!=len(seen) for r in seen.values())):
        raise ValueError("Expected matching CYCLE_SELECT and sweep rows in one complete log")
    out=[]
    for i in sorted(selected):
        a,b=selected[i],seen[i]
        if any(a[k]!=b[k] for k in ("tokens","xg","xp")):
            raise ValueError(f"CYCLE_SELECT/CYCLE_REQUEST mismatch, index={i}")
        out.append(dict(index=i,**a,prompt=b["prompt"],reported_tps=b["reported_tps"]))
    return out


def verify_width_ties(exe, raw, layout, hidden, requests, rows, out):
    by_n={(int(r["tokens"]),r["policy"]):r for r in rows}
    mismatched=[r for r in requests if (r["xg"],r["xp"])!=
                tuple(int(by_n[r["tokens"],"adaptive_mixed"][key]) for key in ("xg","xp"))]
    if not mismatched: return {}
    # Do not assume that two rounded log values prove identical candidate costs.
    # Independently rescore the original widths without pruning using the same
    # simulator. This also checks original widths belong to the mixed grid.
    tie_dir=out/"width_tie_audit"; tie_dir.mkdir()
    lengths=list(dict.fromkeys(r["tokens"] for r in mismatched))
    manifest,_=make_manifest(layout,hidden,lengths,raw)
    path=tie_dir/"manifest.txt";path.write_text(manifest,encoding="ascii")
    grid=tie_dir/"grid.csv"
    proc=subprocess.run([str(exe.resolve()),str(path.resolve()),"--exhaustive","--grid",str(grid.resolve())],
                        check=True,capture_output=True,text=True)
    (tie_dir/"scorer.csv").write_text(proc.stdout,encoding="utf-8")
    entries={(int(r["tokens"]),int(r["xg"]),int(r["xp"])):r for r in csv.DictReader(grid.open(encoding="utf-8"))}
    verified={}
    for a in mismatched:
        exact=entries[a["tokens"],a["xg"],a["xp"]]
        m=by_n[a["tokens"],"adaptive_mixed"]
        cost=float(exact["predicted_ms"])
        if exact["mixed"]!="1" or abs(cost-float(m["predicted_ms"]))>1e-9*max(1,cost):
            raise ValueError(f"Recorded widths differ and are not a same-cost mixed candidate, index={a['index']}")
        verified[a["index"]]=cost
    return verified


def compare_requests(requests, rows, out, ties):
    by_n={(int(r["tokens"]),r["policy"]):r for r in rows}
    result=[]
    for a in requests:
        n=a["tokens"]
        m,h,f=[by_n[n,k] for k in POLICIES]
        width_match=(int(m["xg"]),int(m["xp"]))==(a["xg"],a["xp"])
        match=abs(float(m["predicted_ms"])-a["predicted_ms"])<=.001 and int(m["domain_pairs"])==a["tried"]
        if not match or (not width_match and a["index"] not in ties):
            raise ValueError(f"Recorded mixed result disagrees at index={a['index']}; check exact profile/layout")
        result.append(dict(index=a["index"],prompt=a["prompt"],tokens=n,
                           recorded_xg=a["xg"],recorded_xp=a["xp"],recorded_predicted_ms=a["predicted_ms"],
                           reported_tps=a["reported_tps"],recorded_planner_ms=a["planner_ms"],
                           mixed_replay_match=True,mixed_width_exact=width_match,
                           replayed_original_ms=ties.get(a["index"],m["predicted_ms"]),
                           mixed_replay_xg=m["xg"],mixed_replay_xp=m["xp"],mixed_predicted_ms=m["predicted_ms"],
                           homogeneous_xg=h["xg"],homogeneous_xp=h["xp"],homogeneous_predicted_ms=h["predicted_ms"],
                           oracle_xg=f["xg"],oracle_xp=f["xp"],oracle_predicted_ms=f["predicted_ms"],
                           mixed_regret_lower_pct=m["regret_lower_pct"],mixed_regret_upper_pct=m["regret_upper_pct"],
                           oracle_certificate_gap=f["certificate_relative_gap"],oracle_full_exact=f["oracle_full_exact"],
                           mixed_cloud_search_ms=m["search_ms"],homogeneous_cloud_search_ms=h["search_ms"],
                           oracle_cloud_search_ms=f["search_ms"],oracle_cloud_cumulative_ms=f["cumulative_ms"],
                           predicted_savings_ms=float(m["predicted_ms"])-float(f["predicted_ms"])))
    with (out/"requests_compare.csv").open("w",encoding="utf-8",newline="") as fo:
        w=csv.DictWriter(fo,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    mixed=sum(float(x["mixed_predicted_ms"]) for x in result)
    homo=sum(float(x["homogeneous_predicted_ms"]) for x in result)
    full=sum(float(x["oracle_predicted_ms"]) for x in result)
    def stats(key):
        a=[float(r[key]) for r in result]
        return dict(mean=statistics.mean(a),median=statistics.median(a),max=max(a),sum=sum(a))
    meta=dict(requests=len(result),unique_lengths=len({r["tokens"] for r in result}),
              matched_mixed_cost=len(result),matched_mixed_width=sum(r["mixed_width_exact"] for r in result),
              verified_width_ties=len(ties),mixed_total_ms=mixed,homogeneous_total_ms=homo,oracle_total_ms=full,
              oracle_improvement_pct=100*(mixed-full)/mixed,
              strictly_improved=sum(float(r["oracle_predicted_ms"])+1e-7<float(r["mixed_predicted_ms"]) for r in result),
              heterogeneous_improved=sum(float(r["oracle_predicted_ms"])+1e-7<float(r["homogeneous_predicted_ms"]) for r in result),
              max_mixed_regret_pct=max(float(r["mixed_regret_upper_pct"]) for r in result),
              exact_full=all(r["oracle_full_exact"]=="true" for r in result),
              timings_ms={k:stats(k) for k in ("recorded_planner_ms","mixed_cloud_search_ms",
                          "homogeneous_cloud_search_ms","oracle_cloud_search_ms","oracle_cloud_cumulative_ms","predicted_savings_ms")})
    (out/"requests_summary.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(meta,indent=2),flush=True)


def heatmaps(path, summary, out, kind):
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("Heatmaps require numpy and matplotlib; CSV is already saved") from e
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    by_n = {}
    for r in rows: by_n.setdefault(int(r["tokens"]),[]).append(r)
    for n, rr in by_n.items():
        gx=sorted({int(r["xg"]) for r in rr}); px=sorted({int(r["xp"]) for r in rr})
        shape=(len(px),len(gx)); low=np.full(shape,np.nan); exact=np.full(shape,np.nan)
        gi={v:i for i,v in enumerate(gx)}; pi={v:i for i,v in enumerate(px)}
        for r in rr:
            j,i=pi[int(r["xp"])],gi[int(r["xg"])]
            low[j,i]=max(float(r["fast_lb_ms"]),float(r["dag_lb_ms"] or 0))
            if r["predicted_ms"]: exact[j,i]=float(r["predicted_ms"])
        ss=[r for r in summary if int(r["tokens"])==n]
        best=float(next(r for r in ss if r["policy"]=="integer_heterogeneous")["predicted_ms"])
        fig,axes=plt.subplots(1,2,figsize=(12,5.3),layout="constrained")
        cmap=plt.get_cmap("viridis").copy(); cmap.set_bad("#d9d9d9")
        for ax, matrix, title in zip(axes,[low,exact],["Certified lower bounds","Full event simulation (gray = not simulated)"]):
            image=ax.imshow(matrix,origin="lower",aspect="auto",interpolation="nearest",
                            extent=[gx[0]-.5,gx[-1]+.5,px[0]-.5,px[-1]+.5],cmap=cmap)
            fig.colorbar(image,ax=ax,label="Modeled milliseconds")
            ax.set(title=title,xlabel="GPU chunk width",ylabel="Phone chunk width")
            for r,symbol,color in zip(ss,["x","s","*"],["white","#e9bb51","#ff6565"]):
                ax.scatter(int(r["xg"]),int(r["xp"]),marker=symbol,s=90,
                           color=color,edgecolors="black" if symbol!="x" else None,
                           label=r["policy"].replace("integer_",""))
            ax.legend(loc="upper left",fontsize=7)
        fig.suptitle(f"{kind.upper()} — N={n}; best predicted {best:.2f} ms")
        fig.savefig(out/f"heatmap_N{n}.png",dpi=170)
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe",type=Path,required=True,help="built llama-dual-chunk-oracle executable")
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--profile-jsonl",type=Path)
    src.add_argument("--synthetic",action="store_true",help="invented regression profile, not a hardware result")
    ap.add_argument("--layout",default=REFERENCE)
    ap.add_argument("--hidden",type=int,default=5120)
    scope=ap.add_mutually_exclusive_group()
    scope.add_argument("--lengths",type=int,nargs="+")
    scope.add_argument("--requests-log",type=Path,help="validate and compare every request in a prior sweep log")
    ap.add_argument("--out",type=Path,required=True,help="new or empty report directory")
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--exhaustive",action="store_true",help="simulate every integer pair, no pruning")
    mode.add_argument("--budget",type=int,help="maximum oracle scorer calls per scope, mixed seed separate")
    ap.add_argument("--grid",action="store_true",help="write every pair, lower bounds and simulation status")
    ap.add_argument("--heatmap",action="store_true",help="write grid and PNGs (NumPy/matplotlib optional)")
    a=ap.parse_args()
    regions=parse_layout(a.layout)
    requests=parse_requests_log(a.requests_log) if a.requests_log else None
    if requests and a.synthetic: ap.error("requests log requires its matching measured profile")
    a.lengths=list(dict.fromkeys(r["tokens"] for r in requests)) if requests else (a.lengths or [66,460,984,1855])
    if not 1<=a.hidden<=65536 or not all(32<=n<=4096 for n in a.lengths) or len(set(a.lengths))!=len(a.lengths):
        ap.error("hidden must be 1..65536; lengths must be distinct and in 32..4096")
    if a.budget is not None and a.budget<=0: ap.error("budget must be positive")
    if a.out.exists() and any(a.out.iterdir()): ap.error("output directory must be empty")
    if a.synthetic:
        raw=synthetic_profile(regions); provenance="Synthetic costs for regression only."
    else:
        raw=a.profile_jsonl.read_bytes(); provenance=check_config(a.profile_jsonl,a.layout)
    manifest, synthetic=make_manifest(a.layout,a.hidden,a.lengths,raw)
    kind="synthetic" if synthetic else "recorded_profile"
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"profile.jsonl").write_bytes(raw)
    path=a.out/"manifest.txt"; path.write_text(manifest,encoding="ascii")
    cmd=[str(a.exe.resolve()),str(path.resolve())]
    if a.exhaustive: cmd.append("--exhaustive")
    if a.budget: cmd.extend(["--budget",str(a.budget)])
    if a.grid or a.heatmap: cmd.extend(["--grid",str((a.out/"grid.csv").resolve())])
    process=subprocess.run(cmd,check=True,capture_output=True,text=True)
    (a.out/"scorer.csv").write_text(process.stdout,encoding="utf-8")
    rows=augment(list(csv.DictReader(process.stdout.splitlines())),kind)
    with (a.out/"summary.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    meta=dict(profile_kind=kind,provenance=provenance,profile_sha256=hashlib.sha256(raw).hexdigest(),
              layout=a.layout,hidden=a.hidden,lengths=a.lengths,exhaustive=a.exhaustive,budget=a.budget,
              objective="same present Full Drain-First predictor, not measured hardware time",
              timing="mixed search_ms is current choose; homogeneous/full search_ms include shared precompute separately; cumulative_ms is measured sequential elapsed from before precompute, including preceding seed policies and verification",
              scorer_sha256=hashlib.sha256(a.exe.read_bytes()).hexdigest())
    (a.out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    for r in rows:
        print(f"{kind} N={r['tokens']:>4} {r['policy']:<22} {r['xg']:>3}/{r['xp']:>3} "
              f"pred={float(r['predicted_ms']):9.3f} ms regret=[{float(r['regret_lower_pct']):.5f},"
              f"{float(r['regret_upper_pct']):.5f}]% full={r['simulated']}/{r['domain_pairs']} "
              f"search={float(r['search_ms']):.2f} ms",flush=True)
    if requests:
        (a.out/"requests_source.log").write_bytes(a.requests_log.read_bytes())
        ties=verify_width_ties(a.exe,raw,a.layout,a.hidden,requests,rows,a.out)
        compare_requests(requests,rows,a.out,ties)
    if a.heatmap: heatmaps(a.out/"grid.csv",rows,a.out,kind)


if __name__=="__main__":
    main()
