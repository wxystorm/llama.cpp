"""Replay equal runtime_xg/runtime_xp historical chunks on both peers.
Generate a plan on PC, copy it to phone, then start phone and PC modes.
No inference of missing or unequal historical chunk configurations.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import time

LAYOUT = "G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plan", "pc", "phone"])
    p.add_argument("--plan", default="chunk-plan.json")
    p.add_argument("--history", default=r"E:\llama\llama-tensor-v2\out\32b-fullcycle-optimized-all50-20261127-121502\requests.csv")
    p.add_argument("--prompts", default=r"E:\llama\datasets\sharegpt\sharegpt50_short")
    p.add_argument("--exe", default="./llama-dual")
    p.add_argument("--model")
    p.add_argument("--ip", default="10.169.55.47")
    p.add_argument("--port", default="50052")
    p.add_argument("--out", default="replay-logs")
    a = p.parse_args()
    plan = Path(a.plan)
    if a.mode == "plan":
        rows = []
        with open(a.history, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                name = Path(r.get("prompt", "").replace(chr(92), "/")).name
                if not name.endswith(".txt"):
                    raise ValueError("Missing prompt filename: " + str(r))
                if r.get("status") != "PASS" or r.get("runtime_layout") != LAYOUT:
                    raise ValueError("Historical status/layout mismatch: " + name)
                xg, xp = int(r["runtime_xg"]), int(r["runtime_xp"])
                if xg != xp or not 1 <= xg <= 2048:
                    raise ValueError("Unsupported unequal/invalid actual chunks: " + name)
                rows.append(dict(prompt=name, chunk=xg, historical=r))
        if len(rows) != 50 or len({r["prompt"] for r in rows}) != 50:
            raise ValueError("Expected 50 distinct historical prompts")
        plan.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return
    if not a.model:
        p.error("--model required")
    rows = json.loads(plan.read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(LLAMA_DUAL_WINDOW="16", LLAMA_DUAL_TIMING="1")
    if a.mode == "pc":
        env["LLAMA_DUAL_RESIDENT_WEIGHTS"] = "1"
        files = list(Path(a.prompts).rglob("prompt_*.txt"))
        for row in rows:
            matches = [f for f in files if f.name == row["prompt"]]
            if len(matches) != 1:
                raise ValueError("Missing or ambiguous prompt: " + row["prompt"])
            row["path"] = matches[0]
    for i, row in enumerate(rows, 1):
        env["LLAMA_DUAL_CHUNK"] = str(row["chunk"])
        args = [a.exe, "cycle-" + a.mode, a.model, LAYOUT, a.ip, a.port]
        if a.mode == "pc":
            args += ["8", "cuda", "2", row["path"].read_text(encoding="utf-8-sig")]
        else:
            args += ["6", "4"]
        log = out / ("%03d-%s.log" % (i, row["prompt"]))
        print(i, row["prompt"], "chunk", row["chunk"], flush=True)
        with log.open("wb") as f:
            subprocess.run(args, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        done = re.search(r"CYCLE_DONE " + a.mode + r" [^\r\n]+", log.read_text(encoding="utf-8", errors="replace"))
        if not done:
            raise RuntimeError("Missing completion: " + str(log))
        print(done.group(), flush=True)
        if a.mode == "pc":
            with (out / "requests.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(prompt=row["prompt"], chunk=row["chunk"], metrics=dict(re.findall(r"(\w+)=([^\s]+)", done.group())))) + "\n")
            time.sleep(20)

if __name__ == "__main__":
    main()
