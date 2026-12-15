"""Local CPU regression. Run with python3 tools/dual-llama/smoke.py PATH_TO_LLAMA_DUAL."""
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def exercise(exe, model, k, other):
    ip = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((ip, 0))
        port = str(sock.getsockname()[1])
    log_path = Path(model).with_suffix(".log")
    with log_path.open("wb") as log:
        phone = subprocess.Popen([exe, "phone", model, str(k), ip, port, "2"], stderr=log)
        try:
            deadline = time.monotonic() + 30
            while True:
                data = log_path.read_bytes()
                if b"DUAL_READY" in data:
                    break
                if phone.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(data[-1500:])
                time.sleep(0.05)
            pc = subprocess.run(
                [exe, "pc", model, str(other), ip, port, "2", "0", "4", "0"*150, "--check"],
                capture_output=True, timeout=60)
            status = phone.wait(timeout=10)
            if k != other:
                if not (pc.returncode and status and b"incompatible model" in pc.stderr):
                    raise RuntimeError("split mismatch was not rejected")
                print("PASS mismatched split rejected")
                return
            checks = [line for line in pc.stderr.splitlines() if b"DUAL_CHECK" in line]
            if status or pc.returncode or len(checks) != 5 or b"generated=4" not in pc.stderr:
                raise RuntimeError((pc.stderr[-1500:], log_path.read_bytes()[-1500:]))
            print(f"PASS k={k}", *[line.decode() for line in checks], sep="\n")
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

    invalid = subprocess.run(
        [sys.argv[1], "phone", path, "2", "127.0.0.1", "19621", "2", "--htp", "3"],
        capture_output=True, timeout=10)
    if not invalid.returncode or b"more HTP sessions than phone layers" not in invalid.stderr:
        raise RuntimeError("invalid HTP session count was not rejected")
    print("PASS excess HTP sessions rejected")
