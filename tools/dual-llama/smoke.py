"""Local CPU regression. Run with python3 tools/dual-llama/smoke.py PATH_TO_LLAMA_DUAL."""
from pathlib import Path
import os
import socket
import subprocess
import sys
import tempfile
import time


def exercise(exe, model, k, other, mode="0", banks=0):
    env = dict(os.environ, LLAMA_DUAL_TIMING=mode)
    ip = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((ip, 0))
        port = str(sock.getsockname()[1])
    log_path = Path(model).with_suffix(".log")
    with log_path.open("wb") as log:
        worker = [exe, "cycle-phone" if banks else "phone", model, str(k), ip, port, "2"]
        if banks:
            worker.append("0")
        phone = subprocess.Popen(worker, stderr=log, env=env)
        try:
            deadline = time.monotonic() + 30
            while True:
                data = log_path.read_bytes()
                if b"DUAL_READY" in data:
                    break
                if phone.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(data[-1500:])
                time.sleep(0.05)
            cmd = [exe, "cycle-pc" if banks else "pc", model, str(other), ip, port, "2"]
            cmd += ["cpu", str(banks), "0"*383] if banks else ["0", "4", "0"*150]
            pc = subprocess.run(cmd + ["--check"],
                capture_output=True, timeout=60, env=env)
            status = phone.wait(timeout=10)
            if k != other:
                reason = b"layout mismatch" if banks else b"incompatible model"
                if not (pc.returncode and status and reason in pc.stderr):
                    raise RuntimeError("split mismatch was not rejected")
                print("PASS mismatched split rejected")
                return
            if banks:
                data = log_path.read_bytes()
                checks = [line for line in pc.stderr.splitlines() if b"CYCLE_CHECK" in line]
                if (status or pc.returncode or len(checks) != 4 or b"pos=384 n=1" not in checks[-1]
                        or data.count(b"CYCLE_PHONE ") != 20 or pc.stderr.count(b"CYCLE_LOAD ") != 6
                        or pc.stderr.count(b"CYCLE_PC ") != 24 or b"CYCLE_DONE phone" not in data):
                    raise RuntimeError((pc.stderr[-2000:], data[-1500:]))
                print(f"PASS 64-layer cycle banks={banks}", *[line.decode() for line in checks], sep="\n")
                return
            checks = [line for line in pc.stderr.splitlines() if b"DUAL_CHECK" in line]
            if status or pc.returncode or len(checks) != 5 or b"generated=4" not in pc.stderr:
                raise RuntimeError((pc.stderr[-1500:], log_path.read_bytes()[-1500:]))
            for data in (pc.stderr, log_path.read_bytes()):
                for marker in (b"DUAL_GRAPH ", b"DUAL_CHUNK "):
                    if data.count(marker) != (0 if mode == "0" else 5):
                        raise RuntimeError((mode, marker, data[-1200:]))
                if (b"DUAL_SPLIT " in data) != (mode == "2"):
                    raise RuntimeError("incorrect split timing mode")
            if mode != "0":
                if b"decode_steps=3" not in pc.stderr:
                    raise RuntimeError("incorrect decode count")
                pc_log = Path(model).with_suffix(".pc.log")
                pc_log.write_bytes(pc.stderr)
                subprocess.run([sys.executable, str(Path(__file__).with_name("timing.py")),
                                pc_log, log_path, "-o", Path(model).with_suffix(".csv")], check=True)
            print(f"PASS k={k} mode={mode}", *[line.decode() for line in checks], sep="\n")
        finally:
            if phone.poll() is None:
                phone.kill()
                phone.wait()


with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / "tiny.gguf")
    subprocess.run([sys.executable, str(Path(__file__).with_name("tiny.py")), path], check=True)
    for split in (1, 2, 3):
        exercise(sys.argv[1], path, split, split)
    exercise(sys.argv[1], path, 2, 1)
    for mode in ("1", "2"):
        exercise(sys.argv[1], path, 2, 2, mode)

    invalid = subprocess.run(
        [sys.argv[1], "phone", path, "2", "127.0.0.1", "19621", "2", "--htp", "3"],
        capture_output=True, timeout=10)
    if not invalid.returncode or b"more HTP sessions than phone layers" not in invalid.stderr:
        raise RuntimeError("invalid HTP session count was not rejected")
    print("PASS excess HTP sessions rejected")

    cycle = str(Path(tmp) / "cycle.gguf")
    subprocess.run([sys.executable, str(Path(__file__).with_name("tiny.py")), cycle, "64"], check=True)
    layout = "G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7"
    for banks in (1, 2):
        exercise(sys.argv[1], cycle, layout, layout, banks=banks)
    exercise(sys.argv[1], cycle, layout, layout.replace("G7,P4", "G6,P5", 1), banks=2)
