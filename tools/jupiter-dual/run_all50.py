#!/usr/bin/env python3
"""Jupiter DP over the dual-llama contiguous-layer executor, not Cycle Planner."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from jupiter_planner import QProfile, solve_sequence, sequence_missing_points, sequence_points
from min_chunk_profile import select_min_chunk
import planning_helpers as h

BACKEND = "dual-llama-jupiter-v1"
GROUPS = (0, 128, 256, 512, 1024)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(path):
    p = Path(path).resolve()
    s = p.stat()
    return dict(path=str(p), bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def fields(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


class Runtime:
    def __init__(self, a, out):
        self.a, self.out = a, out

    def __enter__(self):
        a = self.a
        command = [str(a.exe), "jupiter-pc", str(a.model), str(a.cpu), str(a.gpu), str(a.phone),
                   a.ip, str(a.port), str(a.threads), a.backend, str(a.max_chunk), str(int(a.mmap)), str(a.sessions)]
        if a.check:
            command.append("--check")
        self.log = (self.out / "pc.log").open("ab")
        self.wire = (self.out / "protocol.log").open("a", encoding="utf-8")
        env = dict(os.environ, LLAMA_DUAL_TIMING="0")
        # Never inherit the custom dynamic placement/weight cache configuration.
        for key in tuple(env):
            if key.startswith(("LLAMA_HYBRID_", "LLAMA_REGION_RING_", "LLAMA_JUPITER_", "LLAMA_DUAL_")) and key != "LLAMA_DUAL_TIMING":
                env.pop(key)
        print("Command:", subprocess.list2cmdline(command), flush=True)
        try:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.log, text=True, encoding="utf-8", errors="replace",
                                         env=env, bufsize=1)
            self.read_until("JUPITER_DUAL_READY")
        except BaseException:
            if hasattr(self, "proc"):
                self.proc.kill()
                self.proc.wait()
            self.log.close()
            self.wire.close()
            raise
        return self

    def __exit__(self, exc_type, *_):
        try:
            if self.proc.poll() is None:
                if exc_type is None:
                    self.send("STOP")
                    if self.proc.wait(timeout=60):
                        raise RuntimeError("Jupiter executor failed on shutdown")
                else:
                    self.proc.kill()
                    self.proc.wait()
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.log.close()
            self.wire.close()

    def send(self, line):
        self.wire.write("> " + line + "\n")
        self.wire.flush()
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, marker):
        samples = []
        for raw in self.proc.stdout:
            self.wire.write(raw)
            self.wire.flush()
            if raw.startswith("JUPITER_DUAL_SAMPLE "):
                v = fields(raw)
                samples.append(dict(x=int(v["x"]), y=int(v["y"]), cpu_ms=float(v["cpu_ms"]),
                                    cuda_ms=float(v["cuda_ms"]), phone_ms=float(v["phone_ms"])))
            elif raw.startswith(marker):
                return fields(raw), samples
        raise RuntimeError(f"Jupiter executor stopped (rc={self.proc.wait()}); see {self.out/'pc.log'}")

    def count(self, path):
        self.send("COUNT\t" + str(path))
        row, _ = self.read_until("JUPITER_DUAL_COUNT ")
        return int(row["tokens"])

    def run(self, path, cuts, phase, exact_limit=0, repeat=1, cache=True):
        mode = "profile" if phase != "formal" and phase != "verify" and phase != "smoke" else (
            "formal3" if self.a.policy == "jupiter-dp" and self.a.cpu else "formal")
        signature = dict(phase=phase, mode=mode, path=str(path), prompt_sha=digest(path),
                         cuts=list(cuts), limit=exact_limit, repeat=repeat)
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
        target = self.out / "samples" / f"{key}.json"
        if cache and target.is_file():
            data = load_json(target)
            if data["signature"] != signature:
                raise ValueError("sample identity mismatch")
            return data
        print(f"JUPITER_DUAL_RUN phase={phase} prompt={path.name} cuts={','.join(map(str,cuts))} repeat={repeat}", flush=True)
        self.send("\t".join(("RUN", mode, str(exact_limit), ",".join(map(str, cuts)), str(path))))
        row, samples = self.read_until("JUPITER_DUAL_DONE ")
        if (int(row["tokens"]) != sum(cuts) or int(row["chunks"]) != len(cuts)
                or row["cuts"] != ",".join(map(str,cuts))):
            raise ValueError("runtime did not apply the requested cuts")
        if mode == "profile":
            if [(s["x"], s["y"]) for s in samples] != sequence_points(cuts):
                raise ValueError("profile coverage mismatch")
            if any(s["cuda_ms"] <= 0 or s["phone_ms"] <= 0 or (self.a.cpu and s["cpu_ms"] <= 0)
                   for s in samples):
                raise ValueError("missing positive service measurement")
        elif samples:
            raise ValueError("formal run unexpectedly profiled")
        data = dict(signature=signature, result=row, samples=samples)
        if cache:
            write_json(target, data)
        return data


def get_samples(rt, path, cuts, phase, repeats, points=None, limit=0):
    result = []
    for repeat in range(1, repeats + 1):
        data = rt.run(path, cuts, phase, limit, repeat)
        for sample in data["samples"]:
            if points is None or (sample["x"], sample["y"]) in points:
                result.append(dict(sample, repeat=repeat, phase=phase))
    if points is not None and len(result) != len(points) * repeats:
        raise ValueError("incomplete target measurements")
    return result


def profile_rows(samples, physical, cpu):
    rows = []
    for r in samples:
        if physical:
            stages = [("PC", r["cpu_ms"]+r["cuda_ms"]), ("PHONE_NATIVE", r["phone_ms"])]
        else:
            stages = [("CUDA0", r["cuda_ms"]), ("PHONE_NATIVE", r["phone_ms"])]
            if cpu:
                stages.append(("CPU", r["cpu_ms"]))
        for device, ms in stages:
            # Synchronized local stage service elapsed time; not kernel-only.
            rows.append(dict(x=r["x"], y=r["y"], device=device, input_ms=0,
                             compute_ms=ms, wall_ms=ms, latency_ms=ms))
    return rows


def write_plan(path, a, plans, description):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(f"# {description}\nmodel.pc_layers={a.cpu+a.gpu}\nmodel.cpu_layers={a.cpu}\n" +
                   "".join(f"sequence.{n}={','.join(map(str,cuts))}\n" for n,cuts in sorted(plans.items())),
                   encoding="utf-8")
    tmp.replace(path)


def offline_profile(rt, a, root):
    root.mkdir(parents=True, exist_ok=True)
    # Same original synthetic text stream; raw tokenizer makes exact prefixes
    # possible without changing the actual benchmark prompts.
    src = root / "synthetic.txt"
    text = " ".join(h.WORDS[i % len(h.WORDS)] for i in range(2*h.CONTEXT+32))
    if not src.exists():
        src.write_text(text, encoding="utf-8")
    if src.read_text(encoding="utf-8") != text:
        raise ValueError("synthetic calibration source changed")
    maximum = a.max_chunk
    capacity = h.balanced_fill(h.CONTEXT, h.MIN_PROFILE_CHUNK, maximum)
    rt.run(src, capacity, "capacity", h.CONTEXT)
    write_json(root/"capacity.json", dict(status="PASS", tokens=h.CONTEXT, chunks=capacity,
                                         max_chunk=maximum))
    samples = []
    total = max(512, 2*maximum)
    for x in h.x_grid(maximum):
        cuts = h.calibration_plan(total, [(x,0)], maximum)
        samples.extend(get_samples(rt, src, cuts, "stage2", a.stage2_repeats, [(x,0)], total))
    write_csv(root/"stage2-samples.csv", samples)
    minimum = h.choose_b([dict(r, cuda_compute_ms=r["cuda_ms"], phone_htp_ms=r["phone_ms"]) for r in samples],
                         maximum, a.stage2_repeats)
    write_json(root/"min-chunk.json", minimum)
    b = minimum["b"]
    print(f"JUPITER_DUAL_B b={b} status={minimum['status']}", flush=True)
    samples = []
    for cuts, points in h.training_jobs(b, maximum):
        samples.extend(get_samples(rt, src, cuts, "grid", a.q_repeats, points, sum(cuts)))
    write_csv(root/"q-samples.csv", samples)
    rows = profile_rows(samples, True, a.cpu)
    write_csv(root/"q-profile.csv", rows)
    prof = QProfile(rows, metric="wall_ms")
    held = []
    for x,y in h.holdout_points(b, maximum):
        cuts = h.calibration_plan(x+y, [(x,y)], maximum)
        held.extend(get_samples(rt, src, cuts, "validation", a.q_repeats, [(x,y)], x+y))
    write_csv(root/"validation-samples.csv", held)
    validation = []
    if held:
        held_prof = QProfile(profile_rows(held, True, a.cpu), metric="wall_ms")
        for x,y in h.holdout_points(b, maximum):
            actual, estimate = held_prof.q(x,y), prof.q(x,y)
            validation.append(dict(x=x,y=y,predicted_ms=estimate,measured_ms=actual,
                                   relative_error=abs(estimate-actual)/actual))
        write_csv(root/"validation.csv", validation)
        errors = [v["relative_error"] for v in validation]
        write_json(root/"validation.json", dict(points=len(errors), median_relative_error=statistics.median(errors),
                                              max_relative_error=max(errors), warning_threshold=h.VALIDATION_WARNING,
                                              status="INTERPOLATION_WARNING" if max(errors)>h.VALIDATION_WARNING else "WITHIN_DIAGNOSTIC_THRESHOLD"))
    else:
        write_json(root/"validation.json", dict(status="NO_HOLDOUT_COORDINATES"))
    plans, summary = h.make_all_plans(prof, b, maximum)
    write_plan(root/"sequence.plan", a, plans, "Jupiter original offline DP, 2 devices, k<=8")
    write_csv(root/"plan-summary.csv", summary)
    write_json(root/"profile-ready.json", dict(status="READY", b=b, physical_devices=2, max_dp_chunks=8,
                                             lengths=len(plans), backend=BACKEND))
    return plans


def stage2_profile(rt, a, paths, counts, root):
    path = min(paths, key=lambda p: (abs(counts[p]-357),p.name))
    n = counts[path]
    samples = []
    for x in h.x_grid(a.max_chunk):
        try:
            cuts = h.make_first_chunk_plan(n, x, 8, a.max_chunk)
        except ValueError:
            continue
        samples.extend(get_samples(rt, path, cuts, "stage2", a.stage2_repeats, [(x,0)]))
    write_csv(root/"stage2-samples.csv", samples)
    rows = [dict(status="OK",chunk_tokens=r["x"],pc_compute_ms=r["cuda_ms"],
                 phone_compute_ms=r["phone_ms"]) for r in samples]
    selected, curve, status = select_min_chunk(rows, threshold=.9, min_samples=a.stage2_repeats,
                                               total_tokens=n,max_chunk=a.max_chunk)
    write_json(root/"min-chunk.json", dict(min_chunk=selected.tokens,status=status, prompt=path.name,
                                          candidates=[vars(v) for v in curve]))
    return rows


def exact_plan(rt, a, path, n, b_rows, root):
    chosen, _, status = select_min_chunk(b_rows, threshold=.9, min_samples=a.stage2_repeats,
                                         total_tokens=n,max_chunk=a.max_chunk)
    b = chosen.tokens
    seeds = h.first_chunk_candidates(n,b,a.max_chunk)
    samples = []
    devices = 3 if a.cpu else 2
    for _,cuts in h.print_sweep_plans(n,seeds,b,a.max_chunk,16):
        samples.extend(get_samples(rt,path,cuts,"q-sweep",a.q_repeats))
    write_csv(root/"q-profile-all.csv",profile_rows(samples,False,a.cpu))
    round_no = 0
    while True:
        prof = QProfile(profile_rows(samples,False,a.cpu),metric="wall_ms",require_cpu=bool(a.cpu))
        sol = solve_sequence(prof,n,devices,b,a.max_chunk,16)
        missing = sequence_missing_points(prof,sol.chunks)
        write_plan(root/"candidate.plan",a,{n:sol.chunks},"Jupiter exact-q candidate")
        print(f"JUPITER_DUAL_REFINE prompt={path.name} round={round_no} b={b} missing={missing}",flush=True)
        if not missing:
            break
        if a.max_rounds and round_no >= a.max_rounds:
            raise RuntimeError("Jupiter exact-q DP not fully measured; resume with a larger --max-rounds")
        round_no += 1
        for x,y in missing:
            cuts = h.target_partition(n,x,y,b,a.max_chunk)
            samples.extend(get_samples(rt,path,cuts,"refine",a.refine_repeats,[(x,y)]))
        write_csv(root/"q-profile-refined.csv",profile_rows(samples,False,a.cpu))
    rt.run(path,sol.chunks,"verify")
    write_plan(root/"final.plan",a,{n:sol.chunks},"Jupiter fully measured and verified exact-q DP")
    write_json(root/"sequence-summary.json",dict(status="FULLY_MEASURED_AND_VERIFIED",min_chunk=b,
                                                min_chunk_status=status,chunks=sol.chunks,
                                                prompt_tokens=n,predicted_ms=sol.predicted_ms))
    return sol.chunks


def benchmark(rt,a,paths,counts,out,plans,b_rows):
    results = []
    for path in paths:
        n = counts[path]
        if a.smoke:
            cuts = h.balanced_fill(n,1,min(64,a.max_chunk))
            if len(cuts)>16:
                cuts=h.balanced_fill(n,1,a.max_chunk)
        elif plans is not None:
            cuts = plans[n] if n>1 else [1]
        else:
            cuts = exact_plan(rt,a,path,n,b_rows,out/"calibration"/"plans"/path.stem)
        data = rt.run(path,cuts,"smoke" if a.smoke else "formal")
        r=data["result"]
        row=dict(prompt=path.name,status="PASS",prompt_n=n,chunks=",".join(map(str,cuts)),
                 cpu_layers=a.cpu,gpu_layers=a.gpu,phone_layers=a.phone,
                 policy="SMOKE_FIXED_CONTROL" if a.smoke else a.policy,
                 prefill_ms=float(r["prefill_ms"]),prefill_tps=float(r["prefill_tps"]),
                 head_ms=float(r["head_ms"]),first_id=int(r["first_id"]))
        results.append(row)
        write_csv(out/"requests.csv",results)
        print(f"[{len(results)}/{len(paths)}] {path.name} n={n} {row['prefill_tps']:.3f} tok/s",flush=True)
    summary=[]
    for group in ("all",*GROUPS):
        rs=[r for r in results if group=="all" or int(r["prompt"].split("_")[1])==group]
        if rs:
            summary.append(dict(group=group,count=len(rs),mean_tps=statistics.mean(r["prefill_tps"] for r in rs),
                                weighted_tps=sum(r["prompt_n"] for r in rs)*1000/sum(r["prefill_ms"] for r in rs)))
    write_csv(out/"summary.csv",summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--prompts",type=Path,required=True)
    p.add_argument("--ip",required=True)
    p.add_argument("--port",type=int,default=50053)
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--phone",type=int,required=True)
    p.add_argument("--sessions",type=int,default=4,help="expected phone sessions; must match phone")
    p.add_argument("--backend",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--max-chunk",type=int,default=256)
    p.add_argument("--mmap",action="store_true")
    p.add_argument("--policy",choices=("jupiter-offline-dp","jupiter-dp"),required=True)
    p.add_argument("--stage2-repeats",type=int,default=2)
    p.add_argument("--q-repeats",type=int,default=2)
    p.add_argument("--refine-repeats",type=int,default=2)
    p.add_argument("--max-rounds",type=int,default=0)
    p.add_argument("--start",type=int,default=1,help="1-based first formal prompt in sorted ShareGPT50 order")
    p.add_argument("--limit",type=int,default=50,help="maximum formal requests from --start")
    p.add_argument("--smoke",action="store_true",help="fixed chunk executor validation only; not DP results")
    p.add_argument("--check",action="store_true",help="CPU synthetic model verification only; loads full model")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--profile-tag",default="",help="identify phone binary and hardware")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if min(a.gpu,a.phone,a.threads,a.start,a.limit,a.stage2_repeats,a.q_repeats,a.refine_repeats)<1 or a.cpu<0:
        p.error("invalid layers, repeats, threads, start or limit")
    if not 0<=a.sessions<=min(4,a.phone): p.error("invalid session count")
    if a.check and a.backend!="cpu": p.error("--check is for CPU smoke regression only")
    if not (1<=a.max_chunk<=512) or (not a.smoke and a.policy=="jupiter-offline-dp" and (a.max_chunk<256 or a.max_chunk%8)):
        p.error("offline DP requires max-chunk 256..512 in multiples of 8")
    a.exe,a.model,a.prompts,a.out=map(Path.resolve,(a.exe,a.model,a.prompts,a.out))
    paths=sorted((x for x in a.prompts.glob("prompt_*_*.txt") if int(x.name.split("_")[1]) in GROUPS),
                 key=lambda x:(int(x.name.split("_")[1]),x.name))
    if not paths or (not a.smoke and a.limit==50 and len(paths)!=50):
        p.error("expected the ShareGPT50 prompt files")
    if a.start > 1:
        expected = [f"prompt_{group}_{i:02d}.txt" for group in GROUPS for i in range(1,11)]
        if [x.name for x in paths] != expected:
            p.error("--start requires the full ShareGPT50 file set with standard names")
    if a.start > len(paths):
        p.error("--start exceeds the number of prompts")
    formal_paths = paths[a.start-1:a.start-1+a.limit]
    signature=dict(backend=BACKEND,model=identity(a.model),exe=identity(a.exe),cpu=a.cpu,gpu=a.gpu,phone=a.phone,
                   ip=a.ip,port=a.port,sessions=a.sessions,execution_backend=a.backend,threads=a.threads,
                   max_chunk=a.max_chunk,mmap=a.mmap,policy=a.policy,smoke=a.smoke,check=a.check,
                   profile_tag=a.profile_tag,stage2_repeats=a.stage2_repeats,q_repeats=a.q_repeats,
                   refine_repeats=a.refine_repeats, prompt_mode="RAW",
                   formal_start=a.start, formal_count=len(formal_paths),
                   prompts={str(x):digest(x) for x in paths},
                   code={x.name:digest(x) for x in Path(__file__).parent.glob("*.py")})
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=a.out/"manifest.json"
    if manifest.exists():
        if not a.resume or load_json(manifest)!=signature:
            p.error("output exists or configuration changed; choose a new directory or matching --resume")
    else:
        if any(a.out.iterdir()): p.error("output directory is not empty")
        write_json(manifest,signature)
    print(f"JUPITER_DUAL_SELECTION start={a.start} count={len(formal_paths)} "
          f"first={formal_paths[0].name} last={formal_paths[-1].name} profile_candidates={len(paths)}",flush=True)
    start=time.monotonic()
    with Runtime(a,a.out) as rt:
        counts={x:rt.count(x) for x in paths}
        write_json(a.out/"token-cache.json",{x.name:n for x,n in counts.items()})
        plans,b_rows=None,None
        if not a.smoke:
            if a.policy=="jupiter-offline-dp":
                plans=offline_profile(rt,a,a.out/"offline-profile")
            else:
                b_rows=stage2_profile(rt,a,paths,counts,a.out/"calibration"/"stage2")
        benchmark(rt,a,formal_paths,counts,a.out,plans,b_rows)
    print(f"JUPITER_DUAL_SUITE_DONE elapsed_s={time.monotonic()-start:.3f}",flush=True)


if __name__=="__main__":
    main()
