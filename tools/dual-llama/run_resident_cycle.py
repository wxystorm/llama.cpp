"""Fixed-chunk resident PC/Phone experiment (Qwen3-32B, 64 transformer layers).

Run the phone command for each configuration, then 'pc', then 'analyze' with
the matching phone log. No Planner, Banks or custom weight streaming.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess

CHUNKS = (128, 256)
N_LAYERS = 64
N_GPU = 16
PHONE_LAYERS = (16, 20, 24)
PHONE_IP = "10.28.19.233"
PORT = 50052
MODEL = r"E:\llama\models\Qwen3-32B-Q4_K_M.gguf"
PROMPTS = r"E:\llama\datasets\sharegpt\sharegpt50_short"
EXE = r".\build-dual-cuda\bin\Release\llama-dual.exe"


def region_pairs(layout, cycles):
    pattern = r"G([1-9][0-9]*),P([1-9][0-9]*)"
    if not re.fullmatch(pattern + ("," + pattern) * (cycles - 1), layout):
        raise ValueError("layout must contain exactly cycles alternating positive G/P regions")
    return [(int(g), int(p)) for g, p in re.findall(pattern, layout)]


def config(phone_layers, cycles, layout=None, ngl=None):
    if phone_layers not in PHONE_LAYERS or cycles not in (1, 2, 4):
        raise ValueError("expected phone layers 16/20/24 and cycles 1/2/4")
    cpu = N_LAYERS - N_GPU - phone_layers
    if (layout is None) != (ngl is None):
        raise ValueError("specify --layout and --ngl together")
    if layout is None:
        if any(n % cycles for n in (N_GPU, cpu, phone_layers)):
            raise ValueError("each resource must split evenly across cycles")
        layout = ",".join([f"G{(N_GPU + cpu)//cycles},P{phone_layers//cycles}"] * cycles)
        ngl = [N_GPU // cycles] * cycles
    pairs = region_pairs(layout, cycles)
    if sum(p for _, p in pairs) != phone_layers or sum(g + p for g, p in pairs) != N_LAYERS:
        raise ValueError("layout must cover all 64 layers and match --phone-layers")
    if len(ngl) != cycles or any(not 0 <= n <= g for n, (g, _) in zip(ngl, pairs)):
        raise ValueError("--ngl needs one valid GPU layer count per PC region (no head entry)")
    if sum(ngl) != N_GPU:
        raise ValueError("GPU layer counts must sum to 16")
    return dict(layout=layout, ngl=list(ngl) + [0], cycles=cycles,
                gpu_layers=N_GPU, cpu_layers=cpu, phone_layers=phone_layers)


def records(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def make_jobs(a):
    root = Path(a.prompts)
    names = ([a.profile_prompt] if a.phase == "profile" else
             [f"prompt_1024_{i:02}.txt" for i in range(1, 11)])
    inputs = {}
    for name in names:
        matches = list(root.rglob(name))
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous prompt {name} under {root}")
        inputs[name] = matches[0].read_text(encoding="utf-8-sig").encode("utf-8")
    jobs = []
    for chunk in a.chunk or CHUNKS:
        run_names = ([names[0]] * a.repeats if a.phase == "profile" else names)
        for idx, name in enumerate([names[0]] * a.warmups + run_names):
            jobs.append(dict(index=len(jobs) + 1, chunk=chunk, prompt=name,
                             warmup=idx < a.warmups,
                             sha256=hashlib.sha256(inputs[name]).hexdigest()))
    return jobs, inputs


def phone_command(a):
    c = config(a.phone_layers, a.cycles, a.layout, a.ngl)
    # Retain existing Termux library path; do not force a different DSP installation.
    model = a.model or "$HOME/models/Qwen3-32B-Q4_K_M.gguf"
    model_arg = '"' + model + '"' if model.startswith("$HOME/") else shlex.quote(model)
    command = ("LLAMA_DUAL_WINDOW=16 LLAMA_DUAL_COALESCE_TAIL=0 "
               "LLAMA_DUAL_HTP_MAPPING=balanced GGML_HEXAGON_NDEV=4 "
               f"{shlex.quote(a.exe)} cycle-phone-sweep {model_arg} {c['layout']} "
               f"0.0.0.0 {a.port} {a.threads} 4")
    suffix = ""
    if a.layout is not None:
        suffix = "-" + c["layout"].replace(",", "-") + "-ngl" + "-".join(map(str, c["ngl"][:-1]))
    print(command + f" 2>&1 | tee phone-p{a.phone_layers}-c{a.cycles}{suffix}.log")


def run_pc(a):
    c = config(a.phone_layers, a.cycles, a.layout, a.ngl)
    if a.phase == "profile" and a.cycles != 1:
        raise ValueError("profile the single contiguous PC/Phone split before the formal sweep")
    jobs, inputs = make_jobs(a)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = out / "manifest.tsv"
    manifest_rows = []
    for job in jobs:
        f = out / f"prompt-{job['index']:03}.txt"
        f.write_bytes(inputs[job["prompt"]])
        manifest_rows.append(f"{job['chunk']}\t{job['chunk']}\t{f}\n")
    manifest.write_text("".join(manifest_rows), encoding="utf-8")
    metadata = dict(**c, phase=a.phase, jobs=jobs, model=str(Path(a.model).resolve()),
                    ip=a.ip, port=a.port, threads=a.threads, window=16,
                    htp_mapping="balanced", op_offload="native")
    (out / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    env = dict(os.environ, LLAMA_DUAL_RUNTIME_ABLATION="resident-cycle",
               LLAMA_DUAL_RESIDENT_NGL=",".join(map(str, c["ngl"])),
               LLAMA_DUAL_WINDOW="16", LLAMA_DUAL_COALESCE_TAIL="0",
               LLAMA_DUAL_SWEEP_DELAY=str(a.delay), LLAMA_DUAL_PLANNER="0",
               LLAMA_DUAL_PLANNER_ABLATION="full", LLAMA_DUAL_RESIDENT_WEIGHTS="0",
               LLAMA_DUAL_MMAP="0", LLAMA_DUAL_TIMING="0", LLAMA_DUAL_BANK_REUSE="0")
    for key in ("LLAMA_DUAL_PROFILE_REPLAY", "LLAMA_DUAL_NATIVE_PREFIX_NGL", "GGML_OP_OFFLOAD_MIN_BATCH"):
        env.pop(key, None)
    cmd = [str(Path(a.exe).resolve()), "cycle-pc-sweep", a.model, c["layout"],
           a.ip, str(a.port), str(a.threads), "cuda", "0", str(manifest)]
    print(f"layout={c['layout']} ngl={c['ngl']} requests={len(jobs)}", flush=True)
    with (out / "pc.log").open("w", encoding="utf-8", newline="\n") as log:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                log.write(line)
                if line.startswith(("CYCLE_RESIDENT_PLAN ", "CYCLE_RUNTIME_ABLATION ",
                                    "CYCLE_REQUEST role=pc ", "CYCLE_DONE pc ",
                                    "CYCLE_SWEEP_DONE ", "dual-llama:")):
                    print(line.rstrip(), flush=True)
            rc = process.wait()
    if rc:
        raise RuntimeError(f"PC exited {rc}; see {out / 'pc.log'}")
    print(f"Copy the matching phone log to the PC, then run analyze --out {str(out)!r} --phone-log <path>")


def read_log(path, role, metadata):
    c = config(metadata["phone_layers"], metadata["cycles"], metadata["layout"], metadata["ngl"][:-1])
    if any(c[key] != metadata[key] for key in c):
        raise ValueError("inconsistent resident layout metadata")
    pairs = region_pairs(c["layout"], c["cycles"])
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    plans = [records(x) for x in raw.splitlines()
             if x.startswith("CYCLE_PLAN role=cycle-" + role + "-sweep ")]
    if len(plans) != 1 or plans[0].get("layout") != metadata["layout"]:
        raise ValueError(f"{role} layout mismatch")
    if role == "pc":
        m = [records(x) for x in raw.splitlines() if x.startswith("CYCLE_RESIDENT_PLAN ")]
        if len(m) != 1 or any(int(m[0][k]) != metadata[k] for k in ("cpu_layers", "gpu_layers", "phone_layers")):
            raise ValueError("PC layer placement does not match metadata")
        if m[0]["head_only"] != "1":
            raise ValueError("expected a PC head-only Region")
        if any(line.startswith(("CYCLE_LOAD ", "DUAL_WEIGHT_COPY ", "CYCLE_BANK_CAPACITY ", "DUAL_BANK_BIND "))
               for line in raw.splitlines()):
            raise ValueError("custom weight streaming was active")
        # CUDA and HTP loader records verify the expected accelerated layer indices.
        gpu_layers = set()
        for line in raw.splitlines():
            if line.startswith("DUAL_LAYER "):
                r = records(line)
                if r.get("device") == "CUDA0" and r.get("resident_wo_ffn") == "4/4":
                    gpu_layers.add(int(r["layer"]))
        expected = set()
        lo = 0
        for (n, phone_n), ngl in zip(pairs, c["ngl"]):
            expected.update(range(lo + n - ngl, lo + n))
            lo += n + phone_n
        if gpu_layers != expected:
            raise ValueError(f"GPU resident layer verification failed: expected {sorted(expected)}, got {sorted(gpu_layers)}")
    elif metadata.get("htp_mapping") == "balanced":
        mapping = [records(line) for line in raw.splitlines() if line.startswith("CYCLE_HTP_MAPPING ")]
        if len(mapping) != 1 or mapping[0].get("mode") != "balanced" or mapping[0].get("sessions") != "4":
            raise ValueError("Phone HTP mapping/session mismatch")
        layers = {}
        for line in raw.splitlines():
            if line.startswith("DUAL_LAYER "):
                r = records(line)
                if r.get("device", "").startswith("HTP") and r.get("resident_wo_ffn") == "4/4":
                    layers[int(r["layer"])] = r["device"]
        expected = set()
        pos = 0
        for pc_n, phone_n in pairs:
            pos += pc_n
            end = pos + phone_n
            expected.update(range(pos, end))
            pos = end
        if set(layers) != expected or any(list(layers.values()).count(f"HTP{i}") != len(expected)//4 for i in range(4)):
            raise ValueError("Phone resident layer/session verification failed")
    result = {}
    cur = None
    for line in raw.splitlines():
        if line.startswith(f"CYCLE_REQUEST role={role} "):
            idx = int(records(line)["index"])
            if idx in result:
                raise ValueError(f"duplicate {role} request {idx}")
            cur = result[idx] = {"request": records(line), "compute": {}, "tx": {}, "rx": {}}
        if cur is None:
            continue
        comp = f"CYCLE_{role.upper()} "
        if line.startswith(comp):
            r = records(line)
            key = (int(r["g" if role == "pc" else "p"]), int(r["pos"]))
            if key in cur["compute"]:
                raise ValueError(f"duplicate {role} compute {key}")
            cur["compute"][key] = r
        elif line.startswith("CYCLE_PC_SEND " if role == "pc" else "CYCLE_PHONE_TX "):
            r = records(line)
            key = (int(r["region" if role == "pc" else "p"]), int(r["pos"]))
            if key in cur["tx"]: raise ValueError("duplicate send")
            cur["tx"][key] = r
        elif line.startswith("CYCLE_PC_RECV " if role == "pc" else "CYCLE_PHONE_RX "):
            r = records(line)
            key = (int(r["region" if role == "pc" else "p"]), int(r["pos"]))
            if key in cur["rx"]: raise ValueError("duplicate receive")
            cur["rx"][key] = r
        elif line.startswith("CYCLE_RESIDENT_SPAN ") and role == "pc":
            cur["span"] = records(line)
        elif line.startswith(f"CYCLE_DONE {role} "):
            cur["done"] = records(line)
    n = len(metadata["jobs"])
    if sorted(result) != list(range(1, n+1)) or f"CYCLE_SWEEP_DONE role={role} requests={n}" not in raw:
        raise ValueError(f"{role} incomplete or unmatched sweep")
    if any("done" not in x for x in result.values()):
        raise ValueError(f"{role} missing completion")
    return result


def merge_intervals(xs, start, end):
    result = []
    for lo, hi in sorted((max(start, a), min(end, b)) for a, b in xs):
        if lo >= hi:
            continue
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], hi))
        else:
            result.append((lo, hi))
    return result


def duration(xs):
    return sum(b-a for a,b in xs)


def intersect(a, b):
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def interval(r, payload=False, shift=0):
    a = int(r["payload_us" if payload else "begin_us"]) - shift
    b = int(r["end_us"]) - shift
    if a > b: raise ValueError("invalid interval")
    return a, b


def analyze_request(job, pc, phone, cycles):
    chunk = job["chunk"]
    total = int(pc["done"]["tokens"])
    if total != int(phone["done"]["tokens"]) or any(int(r["request"]["xp"]) != chunk or int(r["request"]["xg"]) != chunk for r in (pc, phone)):
        raise ValueError("PC/Phone request mismatch")
    if int(pc["done"]["banks"]) or float(pc["done"]["bank_wait_ms"]) or float(pc["done"]["planner_ms"]):
        raise ValueError("non-resident request")
    positions = list(range(0, total, chunk))
    net_keys = {(p, pos) for p in range(cycles) for pos in positions}
    if any(set(r[k]) != net_keys for r in (pc, phone) for k in ("tx", "rx")):
        raise ValueError("incomplete cross-device transaction sequence")
    for r, expected in ((pc, cycles+1), (phone, cycles)):
        if set(r["compute"]) != {(g,pos) for g in range(expected) for pos in positions}:
            raise ValueError("incomplete compute sequence")
        if any(int(v["n"]) != min(chunk, total-pos) for (g,pos),v in r["compute"].items()):
            raise ValueError("chunk coverage mismatch")
    # Exact local times. Exclude the first (graph cold) chunk and partial tail
    # from per-full-chunk load comparison; use complete request spans for rates.
    full_positions = [p for p in positions if p > 0 and p + chunk <= total]
    if not full_positions:
        raise ValueError("need at least two complete chunks")
    def sum_pos(r, stages, pos):
        return sum(duration([interval(r["compute"][g,pos])]) for g in range(stages))/1000
    pc_ms = statistics.mean(sum_pos(pc, cycles, pos) for pos in full_positions)
    head_ms = statistics.mean(duration([interval(pc["compute"][cycles,pos])])/1000 for pos in full_positions)
    phone_ms = statistics.mean(sum_pos(phone, cycles, pos) for pos in full_positions)
    start, end = interval(pc["span"])
    wall = end-start
    if wall <= 0 or abs(wall/1000 - float(pc["done"]["prefill_ms"])) > .002:
        raise ValueError("invalid PC request span")
    pc_busy = merge_intervals([interval(r) for r in pc["compute"].values()], start,end)
    # Derive per-request clock-offset bounds from causal packet headers.
    # phone clock = PC clock + offset. No comparison of raw independent clocks.
    low = max(int(phone["tx"][k]["begin_us"]) - int(pc["rx"][k]["payload_us"]) for k in net_keys)
    high = min(int(phone["rx"][k]["payload_us"]) - int(pc["tx"][k]["begin_us"]) for k in net_keys)
    if low > high:
        offset = None
    else:
        offset = (low+high)/2
    phone_local_busy = duration([interval(r) for r in phone["compute"].values()])
    row = dict(**job, prompt_n=total, prefill_ms=wall/1000, prefill_tps=total*1e6/wall,
               pc_chunk_ms=pc_ms, phone_chunk_ms=phone_ms, head_chunk_ms=head_ms,
               pc_phone_compute_ratio=pc_ms/phone_ms, full_chunks=len(full_positions),
               pc_busy_ms=duration(pc_busy)/1000, phone_busy_ms=phone_local_busy/1000,
               pc_idle_ms=(wall-duration(pc_busy))/1000, phone_idle_ms=(wall-phone_local_busy)/1000,
               phone_first_compute_ms="", pc_phone_overlap_ratio="", comm_compute_overlap_ratio="",
               clock_uncertainty_ms="", clock_offset_us="", first_id=int(pc["done"]["first_id"]))
    timeline = []
    for side, r, shift in (("PC",pc,0), ("Phone",phone,offset)):
        if shift is None: continue
        for kind, recs, payload in (("compute",r["compute"],False),("send",r["tx"],False),("recv_payload",r["rx"],True)):
            for (stage,pos), rec in recs.items():
                a,b = interval(rec, payload, shift)
                timeline.append(dict(index=job["index"], chunk=chunk, prompt=job["prompt"], warmup=job["warmup"],
                                     device=side, kind=kind, stage=stage, pos=pos,
                                     begin_ms=(a-start)/1000,end_ms=(b-start)/1000))
    if offset is not None:
        phone_busy = merge_intervals([interval(r, shift=offset) for r in phone["compute"].values()],start,end)
        comm = merge_intervals([interval(r) for r in pc["tx"].values()] +
                               [interval(r, True) for r in pc["rx"].values()] +
                               [interval(r, shift=offset) for r in phone["tx"].values()] +
                               [interval(r, True, offset) for r in phone["rx"].values()],start,end)
        compute = merge_intervals(pc_busy+phone_busy,start,end)
        row.update(phone_first_compute_ms=(min(interval(r, shift=offset)[0] for r in phone["compute"].values())-start)/1000,
                   pc_phone_overlap_ratio=intersect(pc_busy,phone_busy)/wall,
                   comm_compute_overlap_ratio=intersect(comm,compute)/duration(comm) if duration(comm) else 0,
                   clock_uncertainty_ms=(high-low)/2000,clock_offset_us=offset)
    return row, timeline


def write_csv(path, rows):
    if not rows: return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(a):
    out = Path(a.out)
    m = json.loads((out/"experiment.json").read_text(encoding="utf-8"))
    pc = read_log(out/"pc.log", "pc", m)
    phone = read_log(a.phone_log, "phone", m)
    rows, timeline = [], []
    for job in m["jobs"]:
        r, t = analyze_request(job, pc[job["index"]], phone[job["index"]], m["cycles"])
        rows.append(r)
        timeline.extend(t)
    write_csv(out/"requests.csv", rows)
    write_csv(out/"timeline.csv", timeline)
    summaries = []
    for chunk in sorted({r["chunk"] for r in rows}):
        measured = [r for r in rows if r["chunk"] == chunk and not r["warmup"]]
        s = dict(layout=m["layout"], cycles=m["cycles"], gpu_layers=m["gpu_layers"],
                 cpu_layers=m["cpu_layers"], phone_layers=m["phone_layers"],chunk=chunk,
                 requests=len(measured))
        for key in ("prefill_tps","prefill_ms","pc_chunk_ms","phone_chunk_ms","head_chunk_ms",
                    "pc_phone_compute_ratio","pc_idle_ms","phone_idle_ms","phone_first_compute_ms",
                    "pc_phone_overlap_ratio","comm_compute_overlap_ratio","clock_uncertainty_ms"):
            v = [r[key] for r in measured if r[key] != ""]
            s[key] = statistics.mean(v) if v else ""
        s["clock_aligned_requests"] = sum(r["clock_offset_us"] != "" for r in measured)
        summaries.append(s)
        print(f"chunk={chunk}: {s['prefill_tps']:.2f} tok/s, PC={s['pc_chunk_ms']:.2f} ms, "
              f"Phone={s['phone_chunk_ms']:.2f} ms, ratio={s['pc_phone_compute_ratio']:.3f}, "
              f"clock aligned={s['clock_aligned_requests']}/{len(measured)}")
    write_csv(out/"summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("pc", "phone"):
        p = sub.add_parser(mode)
        p.add_argument("--phone-layers", type=int, choices=PHONE_LAYERS, required=True)
        p.add_argument("--cycles", type=int, choices=(1,2,4), default=1)
        p.add_argument("--layout", help="custom alternating G/P layout, ending in P")
        p.add_argument("--ngl", type=int, nargs="+", help="resident GPU layer count in each G region (sum 16)")
        p.add_argument("--port", type=int, default=PORT)
        p.add_argument("--threads", type=int, default=8 if mode=="pc" else 6)
        p.add_argument("--model", default=MODEL if mode=="pc" else None)
        p.add_argument("--exe", default=EXE if mode=="pc" else "./llama-dual")
        if mode == "pc":
            p.add_argument("--ip", default=PHONE_IP)
            p.add_argument("--prompts", default=PROMPTS)
            p.add_argument("--phase", choices=("profile", "formal"), default="profile")
            p.add_argument("--profile-prompt", default="prompt_1024_05.txt")
            p.add_argument("--chunk", type=int, choices=CHUNKS, nargs="+")
            p.add_argument("--repeats", type=int, default=3, choices=range(1,11))
            p.add_argument("--warmups", type=int, default=1, choices=range(0,4))
            p.add_argument("--delay", type=int, default=2, choices=range(0,121))
            p.add_argument("--out", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--out", required=True)
    p.add_argument("--phone-log", required=True)
    a = parser.parse_args()
    if a.mode == "pc" and a.chunk and len(set(a.chunk)) != len(a.chunk):
        parser.error("duplicate chunk")
    {"pc":run_pc, "phone":phone_command, "analyze":analyze}[a.mode](a)


if __name__ == "__main__":
    main()
