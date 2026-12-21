"""CPU loopback regression for calibrated G/P sweeps, including P1 and tails."""
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time


def test(exe, root, arch):
    model = root / (arch + ".gguf")
    subprocess.run([sys.executable, str(Path(__file__).with_name("tiny.py")), str(model), "7", arch], check=True)
    layout = "G2,P1,G1,P1,G2"
    rows = []
    for n in (511, 64, 193, 64):
        path = root / f"{n}.txt"
        path.write_text("a"*n)
        rows.append(f"128\t128\t{path}\n")
    manifest = root / "jobs.tsv"
    manifest.write_text("".join(rows))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    args = [str(model), layout, "127.0.0.1", port, "2"]
    env = dict(os.environ, LLAMA_DUAL_PLANNER="1", LLAMA_DUAL_SWEEP_DELAY="0",
               LLAMA_DUAL_WINDOW="16", LLAMA_DUAL_RESIDENT_WEIGHTS="1")
    log = root / "phone.log"
    with log.open("wb") as f:
        phone = subprocess.Popen([exe, "cycle-phone-sweep", *args, "0"], stderr=f, env=env)
        try:
            deadline = time.monotonic() + 30
            while b"DUAL_READY" not in log.read_bytes():
                if phone.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(log.read_text(errors="replace")[-2000:])
                time.sleep(.05)
            pc = subprocess.run([exe, "cycle-pc-sweep", *args, "cpu", "2", str(manifest), "--check"],
                                env=env, capture_output=True, timeout=200)
            if pc.returncode:
                raise RuntimeError(pc.stderr[-2500:], log.read_bytes()[-1000:])
            assert phone.wait(timeout=15) == 0
            assert pc.stderr.count(b"CYCLE_CALIBRATION ") == 1
            assert pc.stderr.count(b"CYCLE_SELECT ") == 4
            assert pc.stderr.count(b"CYCLE_DONE pc ") == 4
            assert b"CYCLE_SWEEP_DONE role=phone requests=4" in log.read_bytes()
            ids = re.findall(rb"CYCLE_DONE pc tokens=\d+ first_id=(\d+)", pc.stderr)
            assert len(ids) == 4 and ids[1] == ids[3]
            assert b"CYCLE_CHECK " in pc.stderr
            print(arch, "PASS", re.findall(rb"CYCLE_SELECT .*", pc.stderr))
        finally:
            if phone.poll() is None:
                phone.kill()
                phone.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for arch in ("qwen3", "llama"):
            test(str(Path(sys.argv[1]).resolve()), Path(tmp), arch)
