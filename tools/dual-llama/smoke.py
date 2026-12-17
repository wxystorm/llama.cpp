"""Local CPU regression. Run with python3 tools/dual-llama/smoke.py PATH_TO_LLAMA_DUAL."""
from pathlib import Path
import os
import re
import struct
import socket
import subprocess
import sys
import tempfile
import time


def exercise(exe, model, k, other, mode="0", banks=0, window=4, other_window=None, prompt_len=383, resident=False):
    env = dict(os.environ, LLAMA_DUAL_TIMING=mode, LLAMA_DUAL_WINDOW=str(window), LLAMA_DUAL_RESIDENT_WEIGHTS="0")
    pc_env = dict(env, LLAMA_DUAL_WINDOW=str(window if other_window is None else other_window),
                  LLAMA_DUAL_RESIDENT_WEIGHTS="1" if resident else "0")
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
            cmd += ["cpu", str(banks), "0"*prompt_len] if banks else ["0", "4", "0"*150]
            pc = subprocess.run(cmd + ["--check"],
                capture_output=True, timeout=120, env=pc_env)
            status = phone.wait(timeout=10)
            if k != other or (other_window is not None and window != other_window):
                reason = (b"window mismatch" if other_window is not None and window != other_window else
                          b"layout mismatch" if banks else b"incompatible model")
                if not (pc.returncode and status and reason in pc.stderr):
                    raise RuntimeError("split mismatch was not rejected")
                print("PASS mismatched handshake rejected")
                return
            if banks:
                data = log_path.read_bytes()
                checks = [line for line in pc.stderr.splitlines() if b"CYCLE_CHECK" in line]
                chunks = (prompt_len + 2 + 127) // 128
                pos, tail = (chunks - 1) * 128, prompt_len + 2 - (chunks - 1) * 128
                if (status or pc.returncode or len(checks) != chunks or f"pos={pos} n={tail}".encode() not in checks[-1]
                        or data.count(b"CYCLE_PHONE ") != chunks * 5 or pc.stderr.count(b"CYCLE_LOAD ") != 6
                        or pc.stderr.count(b"CYCLE_PC ") != chunks * 6 or b"CYCLE_DONE phone" not in data
                        or any(data.count(marker) != chunks * 5 for marker in (b"CYCLE_PHONE_RX ", b"CYCLE_PHONE_TX "))
                        or any(pc.stderr.count(marker) != chunks * 5 for marker in
                               (b"CYCLE_PC_SEND ", b"CYCLE_PC_RECV ", b"CYCLE_RPC "))):
                    raise RuntimeError((pc.stderr[-2000:], data[-1500:]))
                if (pc.stderr.count(b"DUAL_WEIGHT_COPY ") != (6 if resident else 0) or
                        pc.stderr.count(b"CYCLE_HOST_CACHE ") != (1 if resident else 0) or
                        b"DUAL_WEIGHT_COPY " in data):
                    raise RuntimeError("incorrect resident weight accounting")
                pipe = re.search(rb"CYCLE_PIPELINE role=pc window=(\d+) peak_inflight=(\d+) buffers=(\d+) transactions=(\d+)", pc.stderr)
                phone_pipe = re.search(rb"CYCLE_PIPELINE role=phone slots=(\d+) peak_slots=(\d+) transactions=(\d+)", data)
                if not pipe or not phone_pipe:
                    raise RuntimeError("missing pipeline accounting")
                w, peak, buffers, requests = map(int, pipe.groups())
                slots, phone_peak, phone_requests = map(int, phone_pipe.groups())
                if not (w == window and 1 <= peak <= window and buffers == chunks and
                        requests == phone_requests == chunks * 5 and slots == min(window, requests) and
                        1 <= phone_peak <= slots):
                    raise RuntimeError("incorrect pipeline accounting")
                pc_log = Path(model).with_suffix(".pc.log")
                pc_log.write_bytes(pc.stderr)
                subprocess.run([sys.executable, str(Path(__file__).with_name("cycle_timing.py")),
                                pc_log, log_path, "-o", Path(model).with_suffix(".cycle.csv")], check=True)
                print(f"PASS 64-layer cycle banks={banks} window={window} peak={peak} phone_peak={phone_peak}",
                      *[line.decode() for line in checks], sep="\n")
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


def disconnect_phone(exe, model, layout):
    """A partial payload must wake both phone workers rather than hang."""
    ip = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((ip, 0))
        port = sock.getsockname()[1]
    path = Path(model).with_suffix(".disconnect.log")

    def read_exact(sock, n):
        data = bytearray()
        while len(data) < n:
            piece = sock.recv(n - len(data))
            if not piece:
                raise RuntimeError("unexpected EOF during test handshake")
            data.extend(piece)
        return bytes(data)

    with path.open("wb") as log:
        phone = subprocess.Popen([exe, "cycle-phone", model, layout, ip, str(port), "2", "0"],
                                 stderr=log, env=dict(os.environ, LLAMA_DUAL_WINDOW="4"))
        try:
            deadline = time.monotonic() + 30
            while b"DUAL_READY" not in path.read_bytes():
                if phone.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(path.read_bytes()[-1500:])
                time.sleep(0.05)
            with socket.create_connection((ip, port), timeout=5) as sock:
                hello = read_exact(sock, 40)
                sock.sendall(hello[:-4] + struct.pack("<I", 128))
                regions = struct.unpack("<10I", hello)[7]
                sock.sendall(read_exact(sock, regions * 4))
                sock.sendall(struct.pack("<3I", 0, 0, 128) + b"\0" * 4)
            status = phone.wait(timeout=10)
            if not status or b"peer disconnected or timed out" not in path.read_bytes():
                raise RuntimeError("disconnect was not handled")
            print("PASS phone partial-payload disconnect")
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
        for window in (1, 4):
            exercise(sys.argv[1], cycle, layout, layout, banks=banks, window=window)
    exercise(sys.argv[1], cycle, layout, layout, banks=2, window=16, prompt_len=1853)
    exercise(sys.argv[1], cycle, layout, layout, banks=1, window=1, resident=True)
    exercise(sys.argv[1], cycle, layout, layout, banks=2, window=16, prompt_len=1853, resident=True)
    exercise(sys.argv[1], cycle, layout, layout.replace("G7,P4", "G6,P5", 1), banks=2)
    exercise(sys.argv[1], cycle, layout, layout, banks=2, window=4, other_window=1)
    disconnect_phone(sys.argv[1], cycle, layout)
