"""Test static PC Decode KV handoff with a deterministic small CPU model."""
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

LAYOUT = "G1,P1,G1,P1,G2,P1,G1,P1,G1,P1,G2"


def port_pair():
    for _ in range(100):
        with socket.socket() as sock, socket.socket() as kv:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            if port == 65535:
                continue
            try:
                kv.bind(("127.0.0.1", port+1))
            except OSError:
                continue
            return str(port)
    raise RuntimeError("Cannot find two adjacent ports")


def test(exe, model, directory, mmap, overlap):
    shapes = [(24, 32, 65), (48, 24, 91), (24, 32, 65)]
    manifest = directory / "decode.tsv"
    lines = []
    for i, (xg, xp, n) in enumerate(shapes):
        data = ("abcdef9876543210" if i != 1 else "0123456789ABCDEF") * (n // 16 + 1)
        f = directory / f"prompt-{i}.txt"
        f.write_text(data[:n], encoding="utf-8")
        lines.append(f"{xg}\t{xp}\t{f}\n")
    manifest.write_text("".join(lines), encoding="utf-8")
    port = port_pair()
    env = dict(os.environ, LLAMA_DUAL_DECODE_TOKENS="4", LLAMA_DUAL_DECODE_MMAP=str(mmap),
               LLAMA_DUAL_WINDOW="4", LLAMA_DUAL_SWEEP_DELAY="0", LLAMA_DUAL_RESIDENT_WEIGHTS="1",
               LLAMA_DUAL_TIMING="0", LLAMA_DUAL_BANK_REUSE="1", LLAMA_DUAL_PLANNER="0",
               LLAMA_DUAL_RUNTIME_ABLATION="full", LLAMA_DUAL_PLANNER_ABLATION="full",
               LLAMA_DUAL_MMAP="0", LLAMA_DUAL_COALESCE_TAIL="0", LLAMA_DUAL_HTP_MAPPING="legacy")
    env.update(LLAMA_DUAL_KV_OVERLAP=str(overlap), LLAMA_DUAL_KV_FRAGMENT_KIB="16")
    env.pop("LLAMA_DUAL_PROFILE_REPLAY", None)
    phone_path = directory / "phone.log"
    with phone_path.open("wb") as log:
        phone = subprocess.Popen([exe, "cycle-phone-sweep", str(model), LAYOUT, "127.0.0.1", port, "2", "0"],
                                 stderr=log, env=env)
        try:
            deadline = time.monotonic() + 30
            while b"DUAL_READY" not in phone_path.read_bytes():
                if phone.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(phone_path.read_text(errors="replace")[-4000:])
                time.sleep(.05)
            pc = subprocess.run([exe, "cycle-pc-sweep", str(model), LAYOUT, "127.0.0.1", port, "2",
                                 "cpu", "2", str(manifest), "--check"], capture_output=True, env=env, timeout=240)
            (directory / "pc.log").write_bytes(pc.stderr)
            if pc.returncode:
                raise RuntimeError(pc.stderr[-5000:])
            assert phone.wait(timeout=15) == 0, phone_path.read_text(errors="replace")[-4000:]
            h = phone_path.read_bytes()
            assert b"CYCLE_SWEEP_DONE role=phone requests=3" in h
            assert b"CYCLE_SWEEP_DONE role=pc requests=3" in pc.stderr
            assert h.count(b"CYCLE_DECODE_KV role=phone ") == 15
            if overlap:
                kv_rows = re.findall(rb"CYCLE_DECODE_KV role=phone p=(\d+) bytes=(\d+) [^\n]+ fragments=(\d+)", h)
                assert len(kv_rows) == 15
                assert [int(p) for p, _, _ in kv_rows] == list(range(5))*3
                assert all(int(parts) == (int(size)+16383)//16384 for _, size, parts in kv_rows)
            assert pc.stderr.count(b"CYCLE_DECODE_KV role=pc p=") == 15
            assert pc.stderr.count(b"CYCLE_DECODE_KV role=pc g=") == 12
            assert pc.stderr.count(b"CYCLE_DECODE_PREPARE ") == 1
            cases = pc.stderr.split(b"CYCLE_REQUEST role=pc ")[1:]
            assert len(cases) == 3
            fingerprints = []
            total_steps = 0
            for (xg, xp, n), case in zip(shapes, cases):
                prefill, decode = case.split(b"CYCLE_DONE pc ", 1)
                assert b"CYCLE_LOAD " not in decode.split(b"CYCLE_DECODE_DONE ", 1)[0]
                assert b"CYCLE_DECODE_LAYOUT cpu_layers=13 gpu_layers=0 phone_layers=0 retained_banks=2" in decode
                match = re.search(rb"CYCLE_DECODE_DONE prompt=(\d+) first_id=(\d+) requested=4 decode_steps=(\d+) [^\n]+ eog=(\d+) reference=1", decode)
                assert match, decode[-2500:]
                total, _, steps, eog = map(int, match.groups())
                assert total == n + 2 and 0 <= steps <= 4 and (steps == 4 or eog == 1)
                metrics = dict(re.findall(rb"(\w+)=([^\s]+)", match.group(0)))
                assert metrics[b"kv_mode"] == (b"async" if overlap else b"sync")
                assert 0 <= int(metrics[b"kv_overlap_bytes"]) <= int(metrics[b"phone_kv_bytes"])
                if not overlap:
                    assert int(metrics[b"kv_overlap_bytes"]) == 0
                assert float(metrics[b"decode_with_switch_ms"]) + .002 >= (
                    float(metrics[b"switch_ms"]) + float(metrics[b"decode_ms"]))
                total_steps += steps
                checks = re.findall(rb"CYCLE_CHECK pos=(\d+) n=(\d+) rel_l2=([^ ]+) fingerprint=([0-9a-f]+)", case)
                assert len(checks) == (total+xg-1)//xg + steps
                assert [(int(pos), int(width)) for pos,width,_,_ in checks if int(pos) >= total] == [(total+j, 1) for j in range(steps)]
                fingerprints.append([v[3] for v in checks])
            assert total_steps > 0, "fixture terminated at prefill for every prompt"
            assert fingerprints[0] == fingerprints[2], "request state leakage"
            print(f"PASS static Decode, mmap={mmap}, overlap={overlap}, {total_steps} verified forwards")
            return fingerprints
        finally:
            if phone.poll() is None:
                phone.kill()
                phone.wait()


if __name__ == "__main__":
    exe = str(Path(sys.argv[1]).resolve())
    for mode in (0, 1):
        outputs = []
        for overlap in (0, 1):
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                model = directory / "cycle.gguf"
                subprocess.run([sys.executable, str(Path(__file__).with_name("tiny.py")), str(model), "13"], check=True)
                outputs.append(test(exe, model, directory, mode, overlap))
        assert outputs[0] == outputs[1], "KV overlap changed logits"
