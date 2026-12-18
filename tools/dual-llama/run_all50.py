"""Replay the historical 50-prompt actual XG/XP plan on persistent dual llama."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import time

LAYOUT = "G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7"
HERE = Path(__file__).resolve().parent
DEFAULT_HISTORY = HERE / "sharegpt50-historical.csv"
EXPECTED = {f"prompt_{g}_{i:02}.txt" for g in (0, 128, 256, 512, 1024) for i in range(1, 11)}


def load_history(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            r = {k.lower(): v for k, v in raw.items()}
            name = Path((r.get("prompt_file") or r.get("prompt") or "").replace(chr(92), "/")).name
            layout = r.get("runtime_layout") or r.get("layout")
            if r.get("status") != "PASS" or layout != LAYOUT or name not in EXPECTED:
                raise ValueError(f"Invalid historical row (status/layout/name): {name}")
            xg = int(r.get("runtime_xg") or r["actual_xg"])
            xp = int(r.get("runtime_xp") or r["actual_xp"])
            if not (1 <= xg <= 2048 and 1 <= xp <= 2048):
                raise ValueError(f"Invalid actual chunks: {name}")
            rows.append(dict(prompt=name, xg=xg, xp=xp, old_tokens=int(r["prompt_n"]),
                             old_tps=float(r["prefill_tps"]), old_ms=float(r.get("prefill_ms") or r["prompt_ms"])))
    if len(rows) != 50 or {r["prompt"] for r in rows} != EXPECTED:
        raise ValueError("Expected 50 distinct historical prompts")
    # Historical sweep uses the longest anchor first, then ascending groups.
    rows.sort(key=lambda r: (r["prompt"] != "prompt_1024_10.txt",
                             int(r["prompt"].split("_")[1]), r["prompt"]))
    return rows


def prepare(out, rows, prompts):
    files = list(Path(prompts).rglob("prompt_*.txt"))
    jobs = out / "prompts"
    jobs.mkdir()
    lines = []
    for i, row in enumerate(rows, 1):
        matches = [f for f in files if f.name == row["prompt"]]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous prompt: " + row["prompt"])
        # Same newline/BOM normalization as the historical Python HTTP client.
        file = jobs / f"{i:03d}.txt"
        file.write_bytes(matches[0].read_text(encoding="utf-8-sig").encode("utf-8"))
        lines.append(f"{row['xg']}\t{row['xp']}\t{file.resolve()}\n")
    manifest = out / "manifest.tsv"
    manifest.write_text("".join(lines), encoding="utf-8")
    return manifest


def summarize(row, metrics, index):
    tokens = int(metrics["tokens"])
    if (int(metrics["xg"]), int(metrics["xp"])) != (row["xg"], row["xp"]):
        raise ValueError("Runtime chunks disagree with historical plan")
    wall = float(metrics["prefill_ms"])
    plus = float(metrics["preload_plus_prefill_ms"])
    tps = float(metrics["tps"])
    if tokens <= 0 or wall <= 0 or plus < wall:
        raise ValueError("Invalid timing summary")
    return dict(index=index, prompt=row["prompt"], status="PASS", prompt_n=tokens, old_prompt_n=row["old_tokens"],
                token_count_match=int(tokens == row["old_tokens"]), xg=row["xg"], xp=row["xp"],
                prefill_ms=wall, prefill_tps=tps, preload_plus_prefill_ms=plus,
                preload_plus_prefill_tps=tokens * 1000 / plus, pc_cold_ms=float(metrics["pc_cold_ms"]),
                bank_wait_ms=float(metrics["bank_wait_ms"]), load_sum_ms=float(metrics["load_sum_ms"]),
                first_id=int(metrics["first_id"]), old_prefill_ms=row["old_ms"], old_prefill_tps=row["old_tps"],
                throughput_ratio=tps / row["old_tps"])


def run_pc(a, rows):
    out = Path(a.out or ("dual-all50-" + time.strftime("%Y%m%d-%H%M%S"))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = prepare(out, rows, a.prompts)
    (out / "chunk-plan.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    env = dict(os.environ, LLAMA_DUAL_WINDOW=str(a.window), LLAMA_DUAL_TIMING="0",
               LLAMA_DUAL_RESIDENT_WEIGHTS=str(a.resident), LLAMA_DUAL_SWEEP_DELAY=str(a.delay))
    # Remove stale debug instrumentation and the single-request chunk override.
    for key in ("GGML_SCHED_DEBUG", "GGML_OP_OFFLOAD_MIN_BATCH", "LLAMA_DUAL_CHUNK"):
        env.pop(key, None)
    cmd = [a.exe, "cycle-pc-sweep", a.model, LAYOUT, a.ip, str(a.port), str(a.threads or 8), a.backend,
           str(a.banks), str(manifest)]
    print("Output:", out, flush=True)
    print("Command:", subprocess.list2cmdline(cmd), flush=True)
    results = []
    with (out / "pc.log").open("wb") as log, (out / "requests.csv").open("w", newline="", encoding="utf-8") as table, \
            (out / "requests.jsonl").open("w", encoding="utf-8") as records:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        writer = None
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                text = line.decode("utf-8", errors="replace")
                if "CYCLE_REQUEST role=pc " in text:
                    print(text.strip(), flush=True)
                if "CYCLE_DONE pc " not in text:
                    continue
                i = len(results)
                if i >= len(rows):
                    raise RuntimeError("Too many completions")
                metrics = dict(re.findall(r"(\w+)=([^\s]+)", text))
                result = summarize(rows[i], metrics, i + 1)
                results.append(result)
                if writer is None:
                    writer = csv.DictWriter(table, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                table.flush()
                records.write(json.dumps(result) + "\n")
                records.flush()
                print(f"[{i+1:02d}/{len(rows)}] {result['prompt']} "
                      f"n={result['prompt_n']} XG={result['xg']} XP={result['xp']} "
                      f"{result['prefill_tps']:.3f} tok/s "
                      f"token_count_match={result['token_count_match']}", flush=True)
            rc = proc.wait()
            if rc or len(results) != len(rows):
                raise RuntimeError(f"Failed/incomplete sweep: {len(results)}/{len(rows)}, rc={rc}; see {out/'pc.log'}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    groups = sorted({r["prompt"].split("_")[1] for r in results}, key=int)
    stats = []
    for group in ["all"] + groups:
        selected = [r for r in results if group == "all" or r["prompt"].split("_")[1] == group]
        stats.append(dict(group=group, count=len(selected), token_count_matches=sum(r["token_count_match"] for r in selected),
                          mean_tps=sum(r["prefill_tps"] for r in selected) / len(selected),
                          weighted_tps=1000 * sum(r["prompt_n"] for r in selected) / sum(r["prefill_ms"] for r in selected),
                          weighted_tps_with_preload=1000 * sum(r["prompt_n"] for r in selected) /
                          sum(r["preload_plus_prefill_ms"] for r in selected),
                          mean_old_tps=sum(r["old_prefill_tps"] for r in selected) / len(selected)))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    print(f"PASS {len(results)}/{len(rows)}; {out/'summary.csv'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "pc", "phone"])
    p.add_argument("--history", default=str(DEFAULT_HISTORY))
    p.add_argument("--plan", default="chunk-plan.json")
    p.add_argument("--prompts", default=r"E:\llama\datasets\sharegpt\sharegpt50_short")
    p.add_argument("--exe", default="./llama-dual")
    p.add_argument("--model")
    p.add_argument("--ip", default="10.169.55.47")
    p.add_argument("--port", type=int, default=50052)
    p.add_argument("--window", type=int, default=16, choices=range(1, 17))
    p.add_argument("--banks", type=int, default=2, choices=(1, 2))
    p.add_argument("--resident", type=int, default=1, choices=(0, 1))
    p.add_argument("--delay", type=int, default=5, choices=range(121))
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--sessions", type=int, default=4)
    p.add_argument("--threads", type=int, choices=range(1, 257))
    p.add_argument("--limit", type=int, default=50, choices=range(1, 51))
    p.add_argument("--out")
    a = p.parse_args()
    if a.mode == "plan":
        Path(a.plan).write_text(json.dumps(load_history(a.history), indent=2), encoding="utf-8")
        return
    if not a.model:
        p.error("--model required")
    if a.mode == "phone":
        env = dict(os.environ, LLAMA_DUAL_WINDOW=str(a.window), LLAMA_DUAL_TIMING="0")
        subprocess.run([a.exe, "cycle-phone-sweep", a.model, LAYOUT, "0.0.0.0", str(a.port), str(a.threads or 6),
                        str(a.sessions)], env=env, check=True)
    else:
        run_pc(a, load_history(a.history)[:a.limit])


if __name__ == "__main__":
    main()
