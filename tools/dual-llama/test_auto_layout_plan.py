"""Loopback end-to-end regression with a fake native peer and real CPU layout scorer."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from auto_layout_plan import DEFAULT_32B, proof, receive, send

HERE = Path(__file__).resolve().parent
FAKE = r'''
import os, socket, sys
role, model, layout, host, port, *rest = sys.argv[1:]
port = int(port)
if role == "cycle-phone-sweep":
    if os.getenv("FAKE_FAIL_PHONE"):
        sys.exit(5)
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(1)
        print(f"DUAL_READY {host}:{port}", flush=True)
        with server.accept()[0] as client, client.makefile("rwb") as stream:
            assert stream.readline().decode().strip() == layout
            assert stream.readline().decode().strip() == os.environ["LLAMA_DUAL_COALESCE_TAIL"]
            stream.write(b"ok\n")
            stream.flush()
    print("FAKE_PHONE_COMPLETE", flush=True)
else:
    assert role == "cycle-pc-sweep"
    with socket.create_connection((host, port)) as client, client.makefile("rwb") as stream:
        stream.write((layout + "\n" + os.environ["LLAMA_DUAL_COALESCE_TAIL"] + "\n").encode())
        stream.flush()
        assert stream.readline() == b"ok\n"
    widths = [16, 24, 32, 64, 96, 128, 192, 256]
    if os.environ["LLAMA_DUAL_COALESCE_TAIL"] == "1":
        widths.append(320)
    if os.environ.get("LLAMA_DUAL_ADAPTIVE_CHUNKS") == "1":
        widths = [1, 8, 16, 24, 32, 33, 48, 64, 65, 80, 96, 97, 112, 128, 129, 160, 192, 193, 224, 256, 257, 320]
        print("CYCLE_CHUNK_POLICY mode=adaptive")
        print("CYCLE_CHUNK_SEEDS index=1 gpu=128 phone=128")
    if os.getenv("FAKE_BAD_PROFILE"):
        widths.pop()
    for w in widths:
        for i, part in enumerate(layout.split(",")):
            depth = int(part[1:])
            gpu = part[0] == "G"
            print(f"CYCLE_SAMPLE region={i} width={w} chunks=4 compute_ms={depth*(1+w/40)*(1 if gpu else 2)} link_ms={1+w/3} refill_ms={15*depth if gpu else 0}")
    print(f"CYCLE_CALIBRATION samples={len(widths)} elapsed_ms=1000")
    print("CYCLE_SELECT index=1 requested_xg=128 requested_xp=128")
    print("CYCLE_DONE pc tokens=1250 tried=5 predicted_ms=500 prefill_ms=500 planner_ms=1 xg=128 xp=128 tps=2500 preload_plus_prefill_ms=600 bank_wait_ms=0 load_sum_ms=10 first_id=1")
'''


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def check(root, exe, merge, failure=None, adaptive=False):
    fake = root / "fake-dual"
    fake.write_text("#!" + sys.executable + "\n" + FAKE, encoding="utf-8")
    fake.chmod(0o755)
    model = root / "fake.gguf"
    model.touch()
    (root / "prompt_1024_10.txt").write_text("test anchor", encoding="utf-8")
    ctl, data = port(), port()
    while ctl == data:
        data = port()
    common = ["--exe", str(fake), "--model", str(model), "--control-port", str(ctl),
              "--token", "test-pairing", "--timeout", "15"]
    phone_cmd = [sys.executable, str(HERE / "auto_layout_plan.py"), "phone", *common,
                 "--bind", "127.0.0.1", "--port", str(data), "--log-dir", str(root / "phone")]
    if merge:
        phone_cmd.append("--coalesce-tail")
    if adaptive:
        phone_cmd.append("--adaptive-chunks")
    pc_cmd = [sys.executable, str(HERE / "auto_layout_plan.py"), "pc", *common,
              "--ip", "127.0.0.1", "--prompts", str(root), "--planner-exe", str(exe),
              "--out", str(root / "pc"), "--phone-min", "16", "--cycles-min", "4",
              "--cycles-max", "5", "--extra-windows", "0", "--lengths", "92", "335", "830"]
    env = dict(os.environ)
    if failure == "phone":
        env["FAKE_FAIL_PHONE"] = "1"
    if failure == "profile":
        env["FAKE_BAD_PROFILE"] = "1"
    with (root / "phone.log").open("wb") as log:
        phone = subprocess.Popen(phone_cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            limit = time.monotonic() + 10
            while "AUTO_PLAN_READY" not in (root / "phone.log").read_text(errors="replace"):
                assert phone.poll() is None and time.monotonic() < limit
                time.sleep(.02)
            # A wrong pairing proof must never launch a native child.
            with socket.create_connection(("127.0.0.1", ctl), timeout=5) as sock, sock.makefile("rwb") as conn:
                msg = receive(conn, "challenge")
                send(conn, type="auth", proof=proof("wrong", msg["nonce"]))
                assert conn.readline() == b""
            assert not list((root / "phone").glob("profile-*.log"))
            pc = subprocess.run(pc_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=120 if adaptive else 30, env=env)
            rc = phone.wait(timeout=10)
            if failure:
                assert pc.returncode != 0 and rc != 0, pc.stdout
                assert not (root / "pc" / "plan" / "layout-plan.json").exists()
                print(f"failure {failure}: PASS")
                return
            assert pc.returncode == rc == 0, pc.stdout
            out = root / "pc"
            trace = json.loads((out / "auto-plan.json").read_text())
            assert trace["status"] == "complete"
            assert trace["phone"]["adaptive_chunks"] == adaptive
            for i, spec in enumerate(DEFAULT_32B, 1):
                profile = out / f"profile-{i}"
                assert json.loads((profile / "run-config.json").read_text())["config"]["layout"] == spec
                assert "FAKE_PHONE_COMPLETE" in (root / "phone" / f"profile-{i}.log").read_text()
            selected = json.loads((out / "plan" / "layout-plan.json").read_text())
            # Replaying the saved inputs without either live peer must agree.
            replay = subprocess.run([sys.executable, str(HERE / "run_layout_plan.py"),
                    "--exe", str(exe), "--profile-dirs", str(out / "profile-1"), str(out / "profile-2"),
                    "--out", str(root / "offline"), "--bandwidth-mbps", str(trace["bandwidth_mbps"]),
                    "--phone-min", "16", "--phone-max", "16", "--cycles-min", "4", "--cycles-max", "5",
                    "--extra-windows", "0", "--lengths", "92", "335", "830",
                    "--pipeline-refine", "full", "--layout-screen", "none"], capture_output=True, text=True, check=True)
            complete = json.loads((root / "offline" / "layout-plan.json").read_text())
            assert selected["best_by_cycle"] == complete["best_by_cycle"], replay.stdout
            print(f"coalesce={merge}, 2 profiles and offline replay: PASS")
        finally:
            if phone.poll() is None:
                phone.kill()
                phone.wait()


if __name__ == "__main__":
    if os.name == "nt":
        raise SystemExit("Run this fake-native regression on Linux/WSL")
    scorer = Path(sys.argv[1]).resolve()
    for merge, failure, adaptive in ((False, None, False), (True, None, False),
                                      (False, "phone", False), (False, "profile", False), (False, None, True)):
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp), scorer, merge, failure, adaptive)
