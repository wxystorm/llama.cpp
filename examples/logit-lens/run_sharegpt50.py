#!/usr/bin/env python3
"""Start a Logit Lens server, run the original ShareGPT50 files, and summarize."""
import argparse
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

GROUPS = (0, 128, 256, 512, 1024)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-exe", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--prompt-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tag", default=None)
    p.add_argument("--mode", choices=("rank","layer-sim","sublayer","skip-tail"), default="rank", help="Vocabulary rank probe or per-layer residual stream similarity")
    p.add_argument("--tail-layers", type=int, choices=(2,3,4,6,8), default=2, help="number of original tail blocks for skip-tail mode")
    p.add_argument("--tail-mixed", action="store_true", help="also measure the tail as attention-only blocks followed by two full blocks (tail length 4, 6 or 8)")
    p.add_argument("--ngl", default="12")
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--ubatch", type=int, default=2048)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--per-group", type=int, default=10, choices=range(1, 11))
    p.add_argument("--n-predict", type=int, default=129, help="129 generated tokens = up to 128 decode samples")
    p.add_argument("--startup-timeout", type=float, default=1800)
    p.add_argument("--request-timeout", type=float, default=3600)
    a = p.parse_args()
    if a.n_predict < 2 or min(a.ctx, a.batch, a.ubatch, a.threads) < 1 or not (1 <= a.port <= 65535):
        p.error("invalid decode/search configuration; n-predict must be at least 2")
    if a.tail_mixed and (a.mode != "skip-tail" or a.tail_layers not in (4,6,8)):
        p.error("--tail-mixed requires --mode skip-tail --tail-layers 4, 6 or 8")
    exe, model, data, out = (v.resolve() for v in (a.server_exe, a.model, a.prompt_dir, a.out))
    for f in (exe, model):
        if not f.is_file(): p.error(f"file not found: {f}")
    prompts = [(g, data / f"prompt_{g}_{i:02d}.txt") for g in GROUPS for i in range(1, a.per_group + 1)]
    for _, f in prompts:
        if not f.is_file(): p.error(f"missing prompt: {f}")
    stem = {"rank":"ranks","layer-sim":"layer_similarity","sublayer":"sublayer","skip-tail":"skip_tail"}[a.mode]
    ranks, requests, log_path, summary, labeled = (out / x for x in (stem + ".csv", "requests.csv", "server.log", "summary", stem + "_labeled.csv"))
    if any(x.exists() for x in (ranks, requests, log_path, summary, labeled)):
        p.error(f"existing run artifacts at {out}; choose another --out")
    out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", a.port))
        except OSError as e:
            p.error(f"port {a.port} unavailable (stop old server or use --port): {e}")

    env = os.environ.copy()
    env["LLAMA_LOGIT_LENS_CSV"] = str(ranks)
    env["LLAMA_LOGIT_LENS_TAG"] = a.tag or model.stem
    env.pop("LLAMA_LOGIT_LENS", None)
    env.pop("LLAMA_LOGIT_LENS_TAIL_MIXED", None)
    if a.tail_mixed:
        env["LLAMA_LOGIT_LENS_TAIL_MIXED"] = "1"
    env["LLAMA_LOGIT_LENS_MODE"] = a.mode
    if a.mode == "skip-tail":
        env["LLAMA_LOGIT_LENS_TAIL_LAYERS"] = str(a.tail_layers)
    cmd = [str(exe), "-m", str(model), "-ngl", a.ngl, "-c", str(a.ctx),
           "-b", str(a.batch), "-ub", str(a.ubatch), "-t", str(a.threads),
           "--parallel", "1", "--no-cont-batching", "--no-cache-prompt",
           "--no-context-shift", "--temp", "0", "--host", "127.0.0.1", "--port", str(a.port)]
    if a.mode == "skip-tail":
        cmd += ["--kv-unified", "-ctk", "f16", "-ctv", "f16", "-fa", "on"]
    base = f"http://127.0.0.1:{a.port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    print("Server:", subprocess.list2cmdline(cmd), flush=True)
    print("Log:", log_path, flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(exe.parent))
        try:
            deadline = time.monotonic() + a.startup_timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited ({proc.returncode}); see {log_path}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"server not ready; see {log_path}")
                try:
                    with opener.open(base + "/health", timeout=3) as res:
                        if res.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(1)
            print("Server ready", flush=True)
            fields = ["request_number", "prompt", "group", "prompt_tokens", "predict_tokens", "prefill_tps", "decode_tps", "wall_s"]
            with requests.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for i, (g, path) in enumerate(prompts, 1):
                    print(f"[{i}/{len(prompts)}] {path.name}", flush=True)
                    body = dict(prompt=path.read_text(encoding="utf-8-sig"),
                                n_predict=a.n_predict, temperature=0, repeat_penalty=1,
                                cache_prompt=False, stream=False, seed=42)
                    req = urllib.request.Request(base + "/completion",
                          data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json; charset=utf-8"})
                    start = time.monotonic()
                    try:
                        with opener.open(req, timeout=a.request_timeout) as res:
                            result = json.load(res)
                    except urllib.error.HTTPError as exc:
                        detail = exc.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"HTTP {exc.code} for {path.name}: {detail}; see {log_path}") from exc
                    if "error" in result:
                        raise RuntimeError(f"request failed: {result['error']}")
                    t = result.get("timings", {})
                    if "predicted_n" not in t:
                        raise RuntimeError(f"completion lacks timing fields: {path.name}")
                    writer.writerow(dict(request_number=i, prompt=path.name, group=g,
                                         prompt_tokens=t.get("prompt_n"), predict_tokens=t["predicted_n"],
                                         prefill_tps=t.get("prompt_per_second"), decode_tps=t.get("predicted_per_second"),
                                         wall_s=round(time.monotonic() - start, 3)))
                    f.flush()
                    print(f"  generated={t['predicted_n']} decode={t.get('predicted_per_second', 'n/a')} tok/s", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    if not ranks.is_file():
        raise RuntimeError(f"rank CSV was not created; inspect {log_path}")
    # One sequential client, one slot, no retries: request_number maps to the input filenames.
    # Preserve the raw server CSV and label a separate copy for per-group analysis.
    with ranks.open(encoding="utf-8", newline="") as src, labeled.open("w", encoding="utf-8", newline="") as dst:
        reader = csv.DictReader(src)
        required = {"rank":"rank","layer-sim":"cos_prev","sublayer":"point","skip-tail":"path"}[a.mode]
        if not reader.fieldnames or "request_number" not in reader.fieldnames or required not in reader.fieldnames:
            raise RuntimeError("unexpected probe CSV format; rebuild the updated server")
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        seen = set()
        for row in reader:
            if a.mode == "skip-tail" and int(row.get("tail_mixed", 0)) != int(a.tail_mixed):
                raise RuntimeError("skip-tail mixed flag mismatch; rebuild the updated server")
            index = int(row["request_number"])
            if not 1 <= index <= len(prompts):
                raise RuntimeError(f"unexpected request_number={index}; check that no other client used the server")
            g, path = prompts[index-1]
            row["prompt_id"] = path.stem
            row["category"] = str(g)
            seen.add(index)
            writer.writerow(row)
        print(f"Probe observations available for {len(seen)}/{len(prompts)} prompts", flush=True)
    summary_script = {"rank":"summarize.py","layer-sim":"summarize_similarity.py","sublayer":"summarize_sublayer.py","skip-tail":"summarize_skip_tail.py"}[a.mode]
    subprocess.run([sys.executable, str(Path(__file__).resolve().with_name(summary_script)),
                    str(labeled), "--out-dir", str(summary)], check=True)
    print("Completed:", out, flush=True)

if __name__ == "__main__":
    main()
