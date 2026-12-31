"""Run the opt-in Full Cycle prefill / static PC decode sweep."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess

LAYOUT = "G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8"


def fields(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def parse_completion(prefill, decode, prompt, index, steps, kv_mode):
    if int(prefill["tokens"]) != int(decode["prompt"]) or prefill["first_id"] != decode["first_id"]:
        raise RuntimeError("Prefill/decode completion mismatch")
    done = int(decode["decode_steps"])
    if int(decode["requested"]) != steps or not 0 <= done <= steps or (done < steps and decode["eog"] != "1"):
        raise RuntimeError("Unexpected decode step count")
    if int(decode["phone_kv_bytes"]) <= 0:
        raise RuntimeError("Missing phone KV")
    if decode.get("kv_mode") != kv_mode:
        raise RuntimeError("Unexpected KV mode (rebuild both peers)")
    overlap_bytes = int(decode["kv_overlap_bytes"])
    if not 0 <= overlap_bytes <= int(decode["phone_kv_bytes"]) or (kv_mode == "sync" and overlap_bytes):
        raise RuntimeError("Invalid KV overlap count")
    times = {name: float(decode[name]) for name in
             ("pc_export_ms", "switch_ms", "first_step_ms", "decode_ms", "decode_tps",
              "kv_wait_ms", "kv_import_ms", "decode_with_switch_ms", "effective_decode_tps")}
    prefill_ms = float(prefill["prefill_ms"])
    if any(not math.isfinite(v) or v < 0 for v in times.values()) or not math.isfinite(prefill_ms) or prefill_ms <= 0:
        raise RuntimeError("Invalid timing")
    if done and times["decode_ms"] <= 0:
        raise RuntimeError("Missing decode time")
    gap = float(decode["first_decode_gap_ms"])
    if not math.isfinite(gap) or gap < 0 or times["decode_with_switch_ms"] + .002 < times["switch_ms"] + times["decode_ms"]:
        raise RuntimeError("Invalid effective decode time")
    return dict(index=index, prompt=prompt, prompt_n=int(prefill["tokens"]),
                xg=int(prefill["xg"]), xp=int(prefill["xp"]), first_id=int(prefill["first_id"]),
                prefill_ms=prefill_ms, prefill_tps=float(prefill["tps"]),
                preload_plus_prefill_ms=float(prefill["preload_plus_prefill_ms"]),
                decode_steps=done, requested_steps=steps, eog=int(decode["eog"]),
                pc_kv_bytes=int(decode["pc_kv_bytes"]), phone_kv_bytes=int(decode["phone_kv_bytes"]),
                kv_mode=kv_mode, kv_overlap_bytes=overlap_bytes,
                kv_overlap_ratio=overlap_bytes/int(decode["phone_kv_bytes"]),
                **times, first_decode_gap_ms=gap if done else "",
                prefill_switch_decode_ms=prefill_ms + times["decode_with_switch_ms"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True, help="Prompt file, or directory searched recursively")
    p.add_argument("--pattern", default="prompt_1024_*.txt")
    p.add_argument("--layout", default=LAYOUT)
    p.add_argument("--ip", required=True)
    p.add_argument("--port", type=int, default=50052)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--xg", type=int)
    p.add_argument("--xp", type=int)
    p.add_argument("--planner", action="store_true", help="Run live Full planner calibration (no KV migration during calibration)")
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--kv-mode", choices=("sync", "async"), default="sync",
                   help="Async uses port+1; match LLAMA_DUAL_KV_OVERLAP on phone")
    p.add_argument("--kv-fragment-kib", type=int, default=256)
    p.add_argument("--window", type=int, default=16, choices=range(1, 17))
    p.add_argument("--delay", type=int, default=0, choices=range(121))
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--warmup", type=int, choices=(0, 1), default=1,
                   help="Repeat the first prompt once before measurement (default: 1); 0 disables warmup")
    p.add_argument("--decode-no-mmap", action="store_true", help="Read missing CPU weights at startup instead of mmap + warmup")
    p.add_argument("--check", action="store_true", help="CPU-only full-model logits check; use a tiny GGUF")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    xg = a.chunk if a.xg is None else a.xg
    xp = a.chunk if a.xp is None else a.xp
    if not 1 <= a.decode_tokens <= 2047 or a.limit <= 0 or not all(1 <= x <= 2048 for x in
            (xg, xp)) or (a.check and a.backend != "cpu") or not 16 <= a.kv_fragment_kib <= 1024 or not (
                1 <= a.port <= (65534 if a.kv_mode == "async" else 65535)):
        p.error("invalid decode limit/chunk or --check without CPU")
    root = Path(a.prompts)
    prompts = ([root] if root.is_file() else sorted(root.rglob(a.pattern)))[:a.limit]
    if not prompts or len({f.name for f in prompts}) != len(prompts):
        p.error("no prompts or ambiguous filenames")
    if a.planner:
        # Match the longest-anchor convention used by the Prefill suite.
        anchor = max(prompts, key=lambda f: f.stat().st_size)
        prompts = [anchor] + [f for f in prompts if f != anchor]
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    jobs = out / "prompts"
    jobs.mkdir()
    manifest = out / "manifest.tsv"
    lines = []
    sweep = prompts[:1] * a.warmup + prompts
    for i, f in enumerate(sweep, 1 - a.warmup):
        dest = jobs / f"{i:03d}.txt"
        dest.write_bytes(f.read_text(encoding="utf-8-sig").encode("utf-8"))
        lines.append(f"{xg}\t{xp}\t{dest}\n")
    manifest.write_text("".join(lines), encoding="utf-8")
    env = dict(os.environ, LLAMA_DUAL_DECODE_TOKENS=str(a.decode_tokens),
               LLAMA_DUAL_DECODE_MMAP=str(int(not a.decode_no_mmap)),
               LLAMA_DUAL_KV_OVERLAP=str(int(a.kv_mode == "async")),
               LLAMA_DUAL_KV_FRAGMENT_KIB=str(a.kv_fragment_kib),
               LLAMA_DUAL_RESIDENT_WEIGHTS="1", LLAMA_DUAL_BANK_REUSE="1", LLAMA_DUAL_MMAP="0",
               LLAMA_DUAL_PLANNER=str(int(a.planner)), LLAMA_DUAL_PLANNER_ABLATION="full",
               LLAMA_DUAL_RUNTIME_ABLATION="full", LLAMA_DUAL_COALESCE_TAIL="0",
               LLAMA_DUAL_WINDOW=str(a.window), LLAMA_DUAL_SWEEP_DELAY=str(a.delay), LLAMA_DUAL_TIMING="0")
    for key in ("LLAMA_DUAL_PROFILE_REPLAY", "LLAMA_DUAL_CHUNK", "GGML_SCHED_DEBUG", "GGML_OP_OFFLOAD_MIN_BATCH"):
        env.pop(key, None)
    cmd = [str(Path(a.exe).resolve()), "cycle-pc-sweep", str(Path(a.model).resolve()), a.layout,
           a.ip, str(a.port), str(a.threads), a.backend, "2", str(manifest)]
    if a.check:
        cmd.append("--check")
    print(subprocess.list2cmdline(cmd), flush=True)
    print(f"Warmup: {a.warmup}; formal requests: {len(prompts)}; KV mode: {a.kv_mode}", flush=True)
    results = []
    completed = 0
    pending = None
    active = False
    saw_mode = False
    saw_done = False
    with (out / "pc.log").open("w", encoding="utf-8") as log, (out / "requests.csv").open("w", newline="", encoding="utf-8") as table:
        writer = None
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace", env=env)
        try:
            for line in proc.stdout:
                log.write(line)
                if "CYCLE_DECODE_MODE role=cycle-pc-sweep " in line:
                    saw_mode = int(fields(line)["max_steps"]) == a.decode_tokens
                elif "CYCLE_REQUEST role=pc " in line:
                    if active or completed >= len(sweep) or int(fields(line)["index"]) != completed + 1:
                        raise RuntimeError("Unexpected PC request index")
                    active = True
                    if completed < a.warmup:
                        print(f"[warmup] {sweep[completed].name}", flush=True)
                elif "CYCLE_DONE pc " in line:
                    if not active or pending is not None:
                        raise RuntimeError("Unexpected prefill completion")
                    pending = fields(line)
                elif "CYCLE_DECODE_DONE " in line:
                    if not saw_mode or not active or pending is None or completed >= len(sweep):
                        raise RuntimeError("Unexpected decode completion")
                    row = parse_completion(pending, fields(line), sweep[completed].name,
                                           completed + 1 - a.warmup, a.decode_tokens, a.kv_mode)
                    completed += 1
                    pending = None
                    active = False
                    if completed <= a.warmup:
                        with (out / "warmup.csv").open("w", newline="", encoding="utf-8") as f:
                            warmup_writer = csv.DictWriter(f, fieldnames=list(row))
                            warmup_writer.writeheader()
                            warmup_writer.writerow(row)
                        log.flush()
                        print(f"[warmup done] prefill={row['prefill_tps']:.3f} tok/s "
                              f"switch={row['switch_ms']:.3f} ms decode={row['effective_decode_tps']:.3f} tok/s (with switch)",
                              flush=True)
                        continue
                    if writer is None:
                        writer = csv.DictWriter(table, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    table.flush()
                    log.flush()
                    results.append(row)
                    print(f"[{len(results)}/{len(prompts)}] {row['prompt']} n={row['prompt_n']} "
                          f"prefill={row['prefill_tps']:.3f} tok/s switch={row['switch_ms']:.3f} ms "
                          f"decode={row['decode_tps']:.3f} effective={row['effective_decode_tps']:.3f} tok/s "
                          f"KV_overlap={row['kv_overlap_ratio']:.1%} ({row['decode_steps']} steps)", flush=True)
                elif "CYCLE_SWEEP_DONE role=pc " in line:
                    saw_done = int(fields(line)["requests"]) == len(sweep)
                elif any(s in line for s in ("CYCLE_DECODE_PREPARE ", "CYCLE_DECODE_LAYOUT ", "CYCLE_SELECT ",
                                              "CYCLE_CALIBRATION ", "CYCLE_KV_MODE ")):
                    print(line.strip(), flush=True)
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if rc or not saw_mode or not saw_done or active or pending or completed != len(sweep) or len(results) != len(prompts):
            raise RuntimeError(f"Incomplete decode sweep {len(results)}/{len(prompts)}, rc={rc}; see {out/'pc.log'}")
    valid = [r for r in results if r["decode_steps"] > 0]
    summary = dict(requests=len(results), warmup_requests=a.warmup, kv_mode=a.kv_mode,
                   requests_with_decode=len(valid),
                   full_decode_requests=sum(r["decode_steps"] == a.decode_tokens for r in results),
                   mean_prefill_tps=sum(r["prefill_tps"] for r in results)/len(results),
                   mean_switch_ms=sum(r["switch_ms"] for r in results)/len(results),
                   mean_kv_wait_ms=sum(r["kv_wait_ms"] for r in results)/len(results),
                   mean_kv_import_ms=sum(r["kv_import_ms"] for r in results)/len(results),
                   mean_kv_overlap_ratio=sum(r["kv_overlap_ratio"] for r in results)/len(results),
                   mean_prefill_switch_ms=sum(r["prefill_ms"]+r["switch_ms"] for r in results)/len(results),
                   mean_decode_tps=sum(r["decode_tps"] for r in valid)/len(valid) if valid else "",
                   weighted_decode_tps=1000*sum(r["decode_steps"] for r in valid)/sum(r["decode_ms"] for r in valid) if valid else "",
                   mean_effective_decode_tps=sum(r["effective_decode_tps"] for r in valid)/len(valid) if valid else "",
                   weighted_effective_decode_tps=1000*sum(r["decode_steps"] for r in valid)/sum(r["decode_with_switch_ms"] for r in valid) if valid else "")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(f"PASS {len(results)}/{len(prompts)}; {out/'summary.csv'}")


if __name__ == "__main__":
    main()
