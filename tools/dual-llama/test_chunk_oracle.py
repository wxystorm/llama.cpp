"""CPU-only regression for the actual offline oracle entry point."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from chunk_policy import merged_width
from run_chunk_oracle import synthetic_profile, make_manifest, parse_layout, parse_profile

HERE=Path(__file__).resolve().parent


def read_csv(path):
    return list(csv.DictReader(path.open(encoding="utf-8",newline="")))


def domain(n,gpu):
    cap=min(320,n//2 if gpu else n)
    widths=set(range(16,cap+1))
    return widths | {merged_width(n,x) for x in widths if merged_width(n,x)<=320}


def check_case(exe, layout_exe, root, layout, lengths, profile=None, require_hetero=False):
    root.mkdir()
    raw=synthetic_profile(parse_layout(layout)) if profile is None else profile
    source=root/"source.jsonl"; source.write_bytes(raw)
    outcomes={}
    for name,extra in [("pruned",[]),("exhaustive",["--exhaustive"]),("budget",["--budget","1"])]:
        path=root/name
        result=subprocess.run([sys.executable,str(HERE/"run_chunk_oracle.py"),
            "--exe",str(exe),"--profile-jsonl",str(source),"--layout",layout,
            "--lengths",*map(str,lengths),"--out",str(path),"--grid",*extra],
            check=True,capture_output=True,text=True)
        outcomes[name]=read_csv(path/"summary.csv")
        print(name,layout,lengths,"PASS",flush=True)
        assert all(r["profile_kind"]=="synthetic" for r in outcomes[name])
    def get(name,n,policy):
        return next(r for r in outcomes[name] if int(r["tokens"])==n and r["policy"]==policy)
    for n in lengths:
        for p in ["adaptive_mixed","integer_homogeneous","integer_heterogeneous"]:
            a,b=get("pruned",n,p),get("exhaustive",n,p)
            for key in ("xg","xp","predicted_ms","m_g","m_p","tail_g","tail_p","domain_pairs"):
                assert a[key]==b[key],(name,n,p,key,a[key],b[key])
            assert int(a["unvisited"])==0 and float(a["certificate_relative_gap"])==0
            t=get("budget",n,p)
            oracle=float(b["predicted_ms"]); lo=float(t["certificate_lower_ms"]); hi=float(t["predicted_ms"])
            assert lo<=oracle+1e-6 and oracle<=hi+1e-6,(n,p,lo,oracle,hi)
            assert int(t["simulated"])+int(t["fast_pruned"])+int(t["dag_pruned"])+int(t["unvisited"])==int(t["domain_pairs"])
            frames=layout.count("P")*math.ceil(n/int(a["xp"]))
            assert int(a["up_frames"])==int(a["down_frames"])==frames
            assert int(a["up_bytes"])==int(a["down_bytes"])==layout.count("P")*n*5120*4
            assert int(a["tail_g"])==n-(int(a["m_g"])-1)*int(a["xg"])
            assert int(a["tail_p"])==n-(int(a["m_p"])-1)*int(a["xp"])
        full=get("exhaustive",n,"integer_heterogeneous")
        assert int(full["domain_pairs"])==len(domain(n,True))*len(domain(n,False))
        assert int(full["simulated"])==int(full["domain_pairs"])
        homo=get("exhaustive",n,"integer_homogeneous")
        assert int(homo["domain_pairs"])==len(domain(n,True)&domain(n,False))
        assert float(full["predicted_ms"])<=float(homo["predicted_ms"])+1e-7
        # Quantify the mixed policy relative to the known full oracle.
        mixed=get("budget",n,"adaptive_mixed")
        true=100*(float(mixed["predicted_ms"])/float(full["predicted_ms"])-1)
        assert float(mixed["regret_lower_pct"])-1e-7<=true<=float(mixed["regret_upper_pct"])+1e-7
    grid=read_csv(root/"exhaustive"/"grid.csv")
    for n in lengths:
        rows=[r for r in grid if int(r["tokens"])==n]
        assert {(int(r["xg"]),int(r["xp"])) for r in rows}=={(g,p) for g in domain(n,True) for p in domain(n,False)}
        assert all(r["status"]=="simulated" and
                   float(r["fast_lb_ms"])<=float(r["dag_lb_ms"])+1e-6<=float(r["predicted_ms"])+2e-6 for r in rows)
        mixed=get("exhaustive",n,"adaptive_mixed")
        assert sum(int(r["mixed"]) for r in rows)==int(mixed["domain_pairs"])
        assert min(float(r["predicted_ms"]) for r in rows if r["mixed"]=="1")==float(mixed["predicted_ms"])
    if require_hetero:
        assert any(r["policy"]=="integer_heterogeneous" and r["xg"]!=r["xp"] for r in outcomes["exhaustive"])
    if layout_exe:
        regions=parse_layout(layout); values,refills,_=parse_profile(raw,regions)
        from chunk_policy import ADAPTIVE_WIDTHS
        lines=["DUAL_LAYOUT_PLAN_V1",f"{sum(d for _,d in regions)} 5120 2 1 {len(ADAPTIVE_WIDTHS)} {len(lengths)}",
               " ".join(map(str,lengths)),layout," ".join(map(str,refills))]
        for x in ADAPTIVE_WIDTHS:
            lines.append(" ".join(map(str,[x,values[x,0][1],*[values[x,r][0] for r in range(len(regions))]])))
        manifest=root/"existing_layout_manifest.txt"; manifest.write_text("\n".join(lines)+"\n")
        old=list(csv.DictReader(subprocess.check_output([str(layout_exe),str(manifest),"--exhaustive"],text=True).splitlines()))
        for r in old:
            m=get("exhaustive",int(r["tokens"]),"adaptive_mixed")
            assert (r["xg"],r["xp"])==(m["xg"],m["xp"]) and abs(float(r["predicted_ms"])-float(m["predicted_ms"]))<1e-7
        print("existing offline layout scorer mixed parity PASS")


def asymmetric(regions):
    """Artificial hardware mismatch makes unequal XG/XP useful."""
    rows=[json.loads(s) for s in synthetic_profile(regions).decode().splitlines()]
    for row in rows:
        if "region" not in row: continue
        d,l=regions[row["region"]]; x=row["width"]
        row["compute_ms"]=(1+.03*x if x<=32 else 35+.1*x) if d=="G" else 6+.02*x
        row["link_ms"]=.1+.005*x
        row["refill_ms"]=3 if d=="G" else 0
    return ("\n".join(map(json.dumps,rows))+"\n").encode()


if __name__=="__main__":
    exe=Path(sys.argv[1]).resolve()
    layout_exe=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else None
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        layout="G3,P2,G4,P1,G3"
        # Odd N exercises the merged effective width ceil(N/2), including
        # N=65, where 33 is legal only through tail coalescing.
        check_case(exe,layout_exe,root/"normal",layout,[32,65,93,129])
        check_case(exe,layout_exe,root/"asymmetric",layout,[97,129],asymmetric(parse_layout(layout)),True)
        try:
            make_manifest(layout,5120,[66],synthetic_profile(parse_layout(layout)).splitlines()[0])
        except ValueError:
            print("incomplete profile rejection PASS")
        else:
            raise AssertionError("incomplete profile was accepted")
    print("All oracle checks PASS")
