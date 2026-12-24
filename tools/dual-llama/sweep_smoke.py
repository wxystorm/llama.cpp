"""Check repeated and asymmetric chunks on a persistent two-process CPU session."""
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

LAYOUT = "G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7"


def test(exe, model, directory, banks, window, reuse=True, quick=False, ablation="full", mixed_cycle=False):
    # Smaller/larger/nondivisible chunks, same-XP reuse, 1-token tail and long prompt.
    shapes = [(24, 48, 65), (32, 75, 73), (48, 96, 167), (32, 96, 190),
              (96, 48, 243), (128, 128, 383), (265, 265, 1853), (32, 96, 190), (32, 96, 190)]
    layout = "G1,P1,G1,P1,G2,P1,G1,P1,G1,P1,G2" if quick else LAYOUT
    phone_stages = 5
    if mixed_cycle:
        layout = "G1,G1,P2,G2,P3,G1,G1,G2" if quick else "G7,G7,P10,G8,P11,G7,G7,G7"
        phone_stages = 2
    if ablation == "wo-multi-cycle":
        layout = "G1,G1,G2,G1,G1,P5,G2" if quick else "G7,G7,G8,G7,G7,P21,G7"
        phone_stages = 1
    native = ablation == "wo-gpu-weight-streaming"
    gpu_stages = 6
    if native:
        layout = "G6,P5,G2" if quick else "G36,P21,G7"
        phone_stages = 1
        gpu_stages = 2
    if quick:
        shapes[6] = (265, 265, 273)
    manifest = directory / "sweep.tsv"
    lines = []
    for i, (xg, xp, n) in enumerate(shapes):
        prompt = directory / f"prompt-{i}.txt"
        # The tiny tokenizer adds two tokens; different repeated characters exercise reset.
        pattern = "0123456789ABCDEF" if i in (3, 7, 8) else "abcdef9876543210"[i % 4:]
        prompt.write_text((pattern * (n // len(pattern) + 1))[:n], encoding="utf-8")
        lines.append(f"{xg}\t{xp}\t{prompt}\n")
    manifest.write_text("".join(lines), encoding="utf-8")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = str(listener.getsockname()[1])
    env = dict(os.environ, LLAMA_DUAL_WINDOW=str(window), LLAMA_DUAL_SWEEP_DELAY="0",
               LLAMA_DUAL_RESIDENT_WEIGHTS=str(int(not native)), LLAMA_DUAL_TIMING="0",
               LLAMA_DUAL_BANK_REUSE=str(int(reuse)), LLAMA_DUAL_PLANNER="0",
               LLAMA_DUAL_RUNTIME_ABLATION=ablation, LLAMA_DUAL_NATIVE_PREFIX_NGL="0")
    phone_path = directory / "phone.log"
    with phone_path.open("wb") as log:
        phone = subprocess.Popen([exe, "cycle-phone-sweep", str(model), layout, "127.0.0.1", port, "2", "0"],
                                 stderr=log, env=env)
        try:
            deadline = time.monotonic() + 30
            while b"DUAL_READY" not in phone_path.read_bytes():
                if phone.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(phone_path.read_text(errors="replace")[-2000:])
                time.sleep(.05)
            pc = subprocess.run([exe, "cycle-pc-sweep", str(model), layout, "127.0.0.1", port, "2",
                                 "cpu", str(banks), str(manifest), "--check"],
                                capture_output=True, env=env, timeout=240)
            (directory / "pc.log").write_bytes(pc.stderr)
            if pc.returncode:
                raise RuntimeError(pc.stderr[-4000:])
            assert phone.wait(timeout=15) == 0
            phone_log = phone_path.read_bytes()
            assert b"CYCLE_SWEEP_DONE role=phone requests=9" in phone_log
            assert b"CYCLE_SWEEP_DONE role=pc requests=9" in pc.stderr
            assert pc.stderr.count(b"CYCLE_HOST_CACHE ") == int(not native)
            assert phone_log.count(b"context_reused=1") == 2
            assert f"CYCLE_BANK_REUSE enabled={int(reuse and not native)}".encode() in pc.stderr
            assert f"CYCLE_RUNTIME_ABLATION mode={ablation}".encode() in pc.stderr
            if mixed_cycle:
                assert b"CYCLE_RUNTIME_ABLATION mode=full async_prefetch=1 drain_first=1 cycles=2 gpu_windows=6 weight_streaming=1" in pc.stderr
            if native:
                assert pc.stderr.count(b"CYCLE_NATIVE_LOAD ") == 2
                assert pc.stderr.count(b"CYCLE_NATIVE_PC_CONTEXT ") == 2 * len(shapes)
                assert b"op_offload=1" in pc.stderr
                assert b"CYCLE_LOAD " not in pc.stderr
                assert b"DUAL_WEIGHT_COPY " not in pc.stderr
                assert b"DUAL_BANK_BIND " not in pc.stderr
                assert b"CYCLE_BANK_CAPACITY " not in pc.stderr
            elif reuse:
                assert pc.stderr.count(b"DUAL_BANK_BIND ") == 6
                assert pc.stderr.count(b"DUAL_WEIGHT_UPLOADER ") == 1
                assert pc.stderr.count(b"CYCLE_BANK_PREPARE ") == 1
                assert pc.stderr.count(b"CYCLE_BANK_CAPACITY ") == banks
                assert len(re.findall(rb"DUAL_WEIGHT_COPY [^\n]* reuse=1", pc.stderr)) == 6 * len(shapes)
            else:
                assert b"DUAL_BANK_BIND " not in pc.stderr
                assert b"CYCLE_BANK_PREPARE " not in pc.stderr
            pc_cases = pc.stderr.split(b"CYCLE_REQUEST role=pc ")[1:]
            phone_cases = phone_log.split(b"CYCLE_REQUEST role=phone ")[1:]
            assert len(pc_cases) == len(phone_cases) == len(shapes)
            fingerprints = []
            max_rel = 0.0
            for i, ((xg, xp, n), p, h) in enumerate(zip(shapes, pc_cases, phone_cases), 1):
                done = re.search(rb"CYCLE_DONE pc tokens=(\d+) [^\n]* xg=(\d+) xp=(\d+)", p)
                assert done, p[-2000:]
                total, actual_xg, actual_xp = map(int, done.groups())
                assert (actual_xg, actual_xp, total) == (xg, xp, n + 2)
                ng, np = (total + xg - 1) // xg, (total + xp - 1) // xp
                checks = re.findall(rb"CYCLE_CHECK pos=(\d+) n=(\d+) rel_l2=([^ ]+) fingerprint=([0-9a-f]+)", p)
                assert len(checks) == ng
                fingerprints.append([v[3] for v in checks])
                max_rel = max(max_rel, *(float(v[2]) for v in checks))
                for stage in range(gpu_stages):
                    rows = re.findall(rb"CYCLE_PC g=" + str(stage).encode() + rb" bank=\d+ pos=(\d+) n=(\d+)", p)
                    assert [(int(a), int(b)) for a, b in rows] == [(j, min(xg, total-j)) for j in range(0, total, xg)]
                for stage in range(phone_stages):
                    rows = re.findall(rb"CYCLE_PHONE p=" + str(stage).encode() + rb" pos=(\d+) n=(\d+)", h)
                    assert [(int(a), int(b)) for a, b in rows] == [(j, min(xp, total-j)) for j in range(0, total, xp)]
                assert p.count(b"CYCLE_PC ") == gpu_stages * ng
                assert h.count(b"CYCLE_PHONE ") == phone_stages * np
                assert p.count(b"CYCLE_PC_SEND ") == p.count(b"CYCLE_PC_RECV ") == phone_stages * np
                assert h.count(b"CYCLE_PHONE_RX ") == h.count(b"CYCLE_PHONE_TX ") == phone_stages * np
                assert p.count(b"CYCLE_DEMAND_REFILL ") == (4 if ablation == "wo-async-prefetch" else 0)
                assert p.count(b"CYCLE_FIFO_CLAIM ") == (6 * ng if ablation == "wo-drain-first" else 0)
                print(f"PASS banks={banks} window={window} request={i} tokens={total} XG={xg} XP={xp}", flush=True)
            assert fingerprints[3] == fingerprints[7] == fingerprints[8], "request state leakage"
            print(f"PASS repeated logits exactly match; max relative L2={max_rel:.8g}", flush=True)
            return fingerprints
        finally:
            if phone.poll() is None:
                phone.kill()
                phone.wait()


if __name__ == "__main__":
    exe = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        model = directory / "cycle.gguf"
        quick = "--quick" in sys.argv[2:]
        mixed_cycle = "--mixed-cycle" in sys.argv[2:]
        if mixed_cycle and "--runtime-ablations" in sys.argv[2:]:
            raise SystemExit("--mixed-cycle uses the full runtime")
        subprocess.run([sys.executable, str(Path(__file__).with_name("tiny.py")), str(model), "13" if quick else "64"], check=True)
        if "--runtime-ablations" in sys.argv[2:]:
            baseline = test(exe, model, directory, 2, 16, quick=quick)
            for mode in ("wo-async-prefetch", "wo-drain-first", "wo-multi-cycle"):
                fingerprints = test(exe, model, directory, 2, 16, quick=quick, ablation=mode)
                if mode != "wo-multi-cycle":
                    assert fingerprints == baseline, "Runtime scheduling changed logits"
                print("PASS", mode, flush=True)
            test(exe, model, directory, 0, 16, quick=quick, ablation="wo-gpu-weight-streaming")
            print("PASS wo-gpu-weight-streaming", flush=True)
            sys.exit(0)
        for banks, window in ((1, 1), (2, 16)):
            reused = test(exe, model, directory, banks, window, quick=quick, mixed_cycle=mixed_cycle)
            if "--bank-reuse-ab" in sys.argv[2:]:
                legacy = test(exe, model, directory, banks, window, reuse=False, quick=quick, mixed_cycle=mixed_cycle)
                assert reused == legacy, "Bank reuse changed logits"
                print(f"PASS exact legacy/reuse fingerprint parity banks={banks}", flush=True)
