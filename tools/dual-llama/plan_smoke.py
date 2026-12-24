"""CPU loopback regression for calibrated G/P sweeps, including P1 and tails."""
import argparse
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time


def check_linear_score(stderr):
    # Recompute the old-style sum directly from live measured samples.
    def records(marker):
        return [dict(re.findall(rb"(\w+)=([^\s]+)", line))
                for line in stderr.splitlines() if line.startswith(marker)]
    samples = {(int(r[b"region"]), int(r[b"width"])): r for r in records(b"CYCLE_SAMPLE ")}
    widths = sorted({width for _, width in samples})
    assert widths == [16, 24, 32, 64, 96, 128, 192, 256]
    assert len(samples) == 5 * len(widths)
    refill = sum(float(samples[4, w][b"refill_ms"]) for w in widths) / len(widths)

    def estimate(region, n, metric):
        for i, w in enumerate(widths):
            if w >= n:
                value = float(samples[region, w][metric])
                if i == 0 or w == n:
                    return value
                lo = widths[i - 1]
                prev = float(samples[region, lo][metric])
                return prev + (value - prev) * (n - lo) / (w - lo)
        raise AssertionError("unprofiled width")

    def score(n, xg, xp):
        return (n / xg * sum(estimate(r, xg, b"compute_ms") for r in (0, 2, 4)) +
                n / xp * sum(estimate(r, xp, b"compute_ms") for r in (1, 3)) +
                4 * n / xp * estimate(0, xp, b"link_ms") + refill)

    for r in records(b"CYCLE_SELECT "):
        n, xg, xp = (int(r[k]) for k in (b"tokens", b"xg", b"xp"))
        candidates = ([16, 24] if n <= 256 else []) + [32, 48, 64, 80, 96, 112, 128, 160, 192, 256]
        pairs = [(g, p) for g in candidates for p in candidates if 2*g <= n and p <= n]
        assert len(pairs) == int(r[b"tried"])
        expected = score(n, xg, xp)
        assert abs(expected - float(r[b"predicted_ms"])) < .01
        assert abs(expected - min(score(n, g, p) for g, p in pairs)) < .01


def test(exe, root, arch, mmap=False, large=False, single_cycle=False, native=False, no_dag=False, mixed_cycle=False):
    model = root / (arch + ".gguf")
    subprocess.run([sys.executable, str(Path(__file__).with_name("tiny.py")), str(model), "80" if large else "7", arch], check=True)
    layout = "G5,P1," * 13 + "G2" if large else "G2,P1,G1,P1,G2"
    if single_cycle:
        layout = "G2,G1,P2,G2"
    if native:
        layout = "G3,P2,G2"
    if mixed_cycle:
        layout = "G1,G1,P1,G1,P1,G1,G1"
    rows = []
    for n in ((64, 64) if large else (511, 64, 193, 64)):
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
               LLAMA_DUAL_WINDOW="16", LLAMA_DUAL_RESIDENT_WEIGHTS=str(int(not mmap and not native)),
               LLAMA_DUAL_MMAP=str(int(mmap)),
               LLAMA_DUAL_NATIVE_PREFIX_NGL="0",
               LLAMA_DUAL_PLANNER_ABLATION="wo-dag" if no_dag else "full",
               LLAMA_DUAL_COALESCE_TAIL="0",
               LLAMA_DUAL_RUNTIME_ABLATION="wo-gpu-weight-streaming" if native else "wo-multi-cycle" if single_cycle else "full")
    log = root / "phone.log"
    with log.open("wb") as f:
        phone = subprocess.Popen([exe, "cycle-phone-sweep", *args, "0"], stderr=f, env=env)
        try:
            deadline = time.monotonic() + 30
            while b"DUAL_READY" not in log.read_bytes():
                if phone.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(log.read_text(errors="replace")[-2000:])
                time.sleep(.05)
            pc = subprocess.run([exe, "cycle-pc-sweep", *args, "cpu", "0" if native else "2", str(manifest), "--check"],
                                env=env, capture_output=True, timeout=600 if large else 200)
            if pc.returncode:
                raise RuntimeError(pc.stderr[-2500:], log.read_bytes()[-1000:])
            assert phone.wait(timeout=15) == 0
            assert pc.stderr.count(b"CYCLE_CALIBRATION ") == 1
            count = len(rows)
            assert pc.stderr.count(b"CYCLE_SELECT ") == count
            assert pc.stderr.count(b"CYCLE_DONE pc ") == count
            assert f"CYCLE_SWEEP_DONE role=phone requests={count}".encode() in log.read_bytes()
            if mixed_cycle:
                assert b"CYCLE_RUNTIME_ABLATION mode=full async_prefetch=1 drain_first=1 cycles=2 gpu_windows=5 weight_streaming=1" in pc.stderr
                assert all(float(v) > 0 for v in re.findall(rb"CYCLE_SELECT [^\n]*predicted_ms=([^\s]+)", pc.stderr))
            if no_dag:
                assert b"CYCLE_RUNTIME_ABLATION mode=full async_prefetch=1 drain_first=1 cycles=2 gpu_windows=3 weight_streaming=1" in pc.stderr
                assert pc.stderr.count(b"CYCLE_PLANNER_ABLATION mode=wo-dag scoring=LINEAR_SUM_NO_QUEUE event_simulation=0") == 1
                check_linear_score(pc.stderr)
            else:
                assert b"CYCLE_PLANNER_ABLATION " not in pc.stderr
            if native:
                assert pc.stderr.count(b"CYCLE_NATIVE_LOAD ") == 2
                assert b"CYCLE_LOAD " not in pc.stderr and b"DUAL_WEIGHT_COPY " not in pc.stderr
                assert b"CYCLE_HOST_CACHE " not in pc.stderr
                assert all(float(v) == 0 for v in re.findall(rb"CYCLE_SAMPLE [^\n]*refill_ms=([^\s]+)", pc.stderr))
                samples = int(re.search(rb"CYCLE_CALIBRATION samples=(\d+)", pc.stderr)[1])
                assert pc.stderr.count(b"CYCLE_NATIVE_PC_CONTEXT ") == 2 * (samples + count)
            elif mmap:
                assert b"CYCLE_WEIGHT_SOURCE mode=MMAP resident=0 mmap=1" in pc.stderr
                assert b"mmap = true, direct_io = false" in pc.stderr
                assert b"mmap = false" not in pc.stderr
                assert b"CYCLE_HOST_CACHE " not in pc.stderr
            else:
                assert b"CYCLE_HOST_CACHE " in pc.stderr
            ids = re.findall(rb"CYCLE_DONE pc tokens=\d+ first_id=(\d+)", pc.stderr)
            assert len(ids) == count and ids[0 if large else 1] == ids[-1]
            assert b"CYCLE_CHECK " in pc.stderr
            print(arch, "wo-dag" if no_dag else "native" if native else "mmap" if mmap else "resident", "80-layer" if large else "7-layer", "PASS", re.findall(rb"CYCLE_SELECT .*", pc.stderr))
        finally:
            if phone.poll() is None:
                phone.kill()
                phone.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--single-cycle", action="store_true")
    parser.add_argument("--mixed-cycle", action="store_true", help="Full runtime with adjacent GPU windows and two Phone regions")
    parser.add_argument("--native-gpg", action="store_true")
    parser.add_argument("--wo-dag", action="store_true")
    parser.add_argument("--70b-layout", dest="large", action="store_true", help="80-layer synthetic Llama, 13 cycles")
    a = parser.parse_args()
    if a.mixed_cycle and (a.single_cycle or a.native_gpg or a.wo_dag or a.large):
        parser.error("--mixed-cycle uses the 7-layer Full Cycle planner")
    if a.wo_dag and (a.native_gpg or a.single_cycle or a.large or a.mmap):
        parser.error("--wo-dag uses the ordinary resident 7-layer Full Cycle model")
    if a.native_gpg and (a.single_cycle or a.large or a.mmap):
        parser.error("--native-gpg uses the ordinary resident 7-layer model")
    if a.single_cycle and a.large:
        parser.error("--single-cycle uses the 7-layer model")
    with tempfile.TemporaryDirectory() as tmp:
        for arch in (("llama",) if a.large else ("qwen3", "llama")):
            test(str(Path(a.exe).resolve()), Path(tmp), arch, a.mmap, a.large, a.single_cycle, a.native_gpg, a.wo_dag, a.mixed_cycle)
