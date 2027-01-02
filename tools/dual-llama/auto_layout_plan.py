"""One phone launch and one PC command for live calibration and offline planning."""
import argparse
from contextlib import contextmanager
import getpass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import select
import socket
import statistics
import subprocess
import threading
import time

import run_all50
import run_layout_plan

# The documented 32B pilots with the 16-layer phone cap.
DEFAULT_32B = (
    "G6,P1,G8,P2,G8,P5,G8,P8,G6,G6,G6",
    "G8,G8,G8,G8,G8,P16,G8",
)
PROTOCOL = "DUAL_AUTO_PLAN_V1"
MAX_MESSAGE = 16384


def validate_layouts(layouts, layers):
    if not 2 <= len(layouts) <= 8 or len(set(layouts)) != len(layouts):
        raise ValueError("Use 2-8 distinct calibration layouts")
    regions = [run_layout_plan.parse_layout(s) for s in layouts]
    if any(sum(n for _, n in r) != layers for r in regions):
        raise ValueError("Calibration layouts must cover all model layers")
    if len({n for r in regions for d, n in r if d == "P"}) < 3:
        raise ValueError("Calibration layouts must cover at least three phone region depths")
    if not any(d == "G" for r in regions for d, n in r[1:-1]):
        raise ValueError("Calibration needs interior GPU regions")
    return regions


def send(stream, **message):
    raw = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
    if len(raw) > MAX_MESSAGE:
        raise ValueError("Control message too long")
    stream.write(raw)
    stream.flush()


def receive(stream, expected):
    raw = stream.readline(MAX_MESSAGE + 1)
    if not raw:
        raise ConnectionError("Calibration peer disconnected")
    if len(raw) > MAX_MESSAGE or not raw.endswith(b"\n"):
        raise ValueError("Invalid control frame")
    msg = json.loads(raw)
    if not isinstance(msg, dict):
        raise ValueError("Invalid control message")
    if msg.get("type") == "error":
        raise RuntimeError("Phone calibration: " + str(msg.get("message")))
    if msg.get("type") != expected:
        raise ValueError(f"Expected {expected}, received {msg.get('type')}")
    return msg


def proof(token, nonce):
    return hmac.new(token.encode(), (PROTOCOL + ":" + nonce).encode(), hashlib.sha256).hexdigest()


def config_for(a):
    return dict(protocol=PROTOCOL, layouts=list(a.layouts), layers=a.layers,
                data_port=a.port, sessions=a.sessions, htp_mapping=a.htp_mapping,
                coalesce_tail=a.coalesce_tail, adaptive_chunks=getattr(a, "adaptive_chunks", False),
                window=16, phone_threads=a.threads)


def phone_environment(config):
    env = dict(os.environ, LLAMA_DUAL_WINDOW="16", LLAMA_DUAL_TIMING="0",
               LLAMA_DUAL_COALESCE_TAIL=str(int(config["coalesce_tail"])),
               LLAMA_DUAL_HTP_MAPPING=config["htp_mapping"],
               GGML_HEXAGON_NDEV=str(config["sessions"]))
    for key in ("LLAMA_DUAL_DECODE_TOKENS", "LLAMA_DUAL_KV_OVERLAP",
                "LLAMA_DUAL_KV_FRAGMENT_KIB", "LLAMA_DUAL_PROFILE_REPLAY"):
        env.pop(key, None)
    return env


@contextmanager
def phone_child(a, config, layout, log_path, control):
    command = [str(a.exe), "cycle-phone-sweep", str(a.model), layout,
               a.bind, str(a.port), str(a.threads), str(a.sessions)]
    ready = threading.Event()
    with log_path.open("wb") as log:
        child = subprocess.Popen(command, env=phone_environment(config),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        def copy_log():
            for line in child.stdout:
                log.write(line)
                log.flush()
                if line.startswith(f"DUAL_READY {a.bind}:{a.port}".encode()):
                    ready.set()
        reader = threading.Thread(target=copy_log, daemon=True)
        reader.start()
        try:
            deadline = time.monotonic() + a.timeout
            while not ready.wait(.2):
                if child.poll() is not None:
                    raise RuntimeError(f"Phone exited before ready (rc={child.returncode}); see {log_path}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Phone preload timed out; see {log_path}")
                # Do not probe the native listening socket: it accepts one peer.
                if select.select([control], [], [], 0)[0]:
                    raise ConnectionError("PC disconnected or sent an unexpected message during preload")
            if child.poll() is not None:
                raise RuntimeError(f"Phone exited at readiness; see {log_path}")
            yield child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            reader.join()
            child.stdout.close()


def serve_phone(a):
    config = config_for(a)
    token = a.token or secrets.token_urlsafe(12)
    logs = a.log_dir or Path("auto-phone-" + time.strftime("%Y%m%d-%H%M%S"))
    logs.mkdir(parents=True, exist_ok=False)
    (logs / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((a.bind, a.control_port))
        listener.listen(1)
        listener.settimeout(a.timeout)
        print(f"AUTO_PLAN_READY {a.bind}:{a.control_port} token={token}", flush=True)
        print(f"Phone logs: {logs}; waiting for one PC calibration session", flush=True)
        while True:
            control, _ = listener.accept()
            with control, control.makefile("rwb") as stream:
                control.settimeout(min(30, a.timeout))
                nonce = secrets.token_hex(24)
                try:
                    send(stream, type="challenge", protocol=PROTOCOL, nonce=nonce)
                    msg = receive(stream, "auth")
                    signature = msg.get("proof")
                    if not isinstance(signature, str) or not hmac.compare_digest(
                            signature.encode("utf-8"), proof(token, nonce).encode("ascii")):
                        raise ValueError("Incorrect calibration token")
                except (OSError, ValueError, RuntimeError):
                    print("Rejected unauthenticated control connection", flush=True)
                    continue
                control.settimeout(a.timeout)
                try:
                    send(stream, type="config", **config)
                    receive(stream, "start")
                    for index, layout in enumerate(a.layouts, 1):
                        log_path = logs / f"profile-{index}.log"
                        print(f"Phone calibration {index}/{len(a.layouts)}: {layout}", flush=True)
                        with phone_child(a, config, layout, log_path, control) as child:
                            send(stream, type="ready", index=index, layout=layout)
                            done = receive(stream, "done")
                            if done.get("index") != index:
                                raise ValueError("Calibration completion index mismatch")
                            rc = child.wait(timeout=a.timeout)
                            if rc:
                                raise RuntimeError(f"Phone calibration failed (rc={rc}); see {log_path}")
                        send(stream, type="complete", index=index)
                    send(stream, type="finished")
                    print("AUTO_PLAN_PHONE_DONE", flush=True)
                    return
                except (Exception, KeyboardInterrupt) as exc:
                    try:
                        send(stream, type="error", message=str(exc)[:1000])
                    except (OSError, ValueError):
                        pass
                    raise


def measured_mbps(profiles, hidden):
    # Existing probe is half the median round-trip time at each width.
    width = min(p[2][-1] for p in profiles)
    ms = statistics.median(p[3][width, 0][1] for p in profiles)
    return width * hidden * 4 * 8 / ms / 1000


def run_pc(a):
    token = a.token or getpass.getpass("Phone calibration token: ")
    if not token:
        raise ValueError("Calibration token is required")
    # Check the anchor before asking the phone to load any weights.
    run_all50.prompt_inputs([{"prompt": "prompt_1024_10.txt"}], a.prompts)
    profiles = []
    dirs = []
    with socket.create_connection((a.ip, a.control_port), timeout=min(30, a.timeout)) as control, control.makefile("rwb") as stream:
        control.settimeout(a.timeout)
        challenge = receive(stream, "challenge")
        if challenge.get("protocol") != PROTOCOL:
            raise ValueError("Unsupported Auto Plan protocol")
        send(stream, type="auth", proof=proof(token, challenge["nonce"]))
        config = receive(stream, "config")
        if config.get("protocol") != PROTOCOL or config["layers"] != a.layers:
            raise ValueError("Phone calibration layer count or protocol mismatch")
        regions = validate_layouts(config["layouts"], a.layers)
        phone_cap = max(sum(n for d, n in r if d == "P") for r in regions)
        gpu_cap = max(n for r in regions for d, n in r[1:-1] if d == "G")
        phone_max = a.phone_max if a.phone_max is not None else phone_cap
        gpu_max = a.gpu_window_max if a.gpu_window_max is not None else gpu_cap
        if not 1 <= a.phone_min <= phone_max <= phone_cap:
            raise ValueError(f"Phone layer bounds exceed calibration envelope ({phone_cap})")
        endpoint_floor = max(min(r[index][1] for r in regions) for index in (0, -1))
        if not endpoint_floor <= gpu_max <= min(32, gpu_cap):
            raise ValueError(f"GPU window bounds exceed calibration envelope ({gpu_cap})")
        if config["window"] != 16 or config["htp_mapping"] not in ("legacy", "rpc"):
            raise ValueError("Unsupported phone settings")
        a.out.mkdir(parents=True, exist_ok=False)
        calibration_start = time.perf_counter()
        metadata = dict(phone={k: v for k, v in config.items() if k != "type"},
                        status="calibrating", profiles=[], pilots=[])
        def record():
            (a.out / "auto-plan.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        record()
        send(stream, type="start")
        for index, layout in enumerate(config["layouts"], 1):
            pilot_start = time.perf_counter()
            ready = receive(stream, "ready")
            if ready.get("index") != index or ready.get("layout") != layout:
                raise ValueError("Phone ready layout mismatch")
            path = a.out / f"profile-{index}"
            print(f"AUTO_CALIBRATION {index}/{len(regions)} layout={layout}", flush=True)
            cmd = ["pc", "--exe", str(a.exe), "--model", str(a.model), "--prompts", str(a.prompts),
                   "--layout", layout, "--ip", a.ip, "--port", str(config["data_port"]),
                   "--threads", str(a.threads), "--backend", "cuda", "--banks", "2", "--resident", "1",
                   "--window", "16", "--planner", "--runtime-ablation", "full", "--limit", "1",
                   "--delay", "0", "--out", str(path)]
            if config.get("adaptive_chunks", False):
                cmd.append("--adaptive-chunks")
            elif config["coalesce_tail"]:
                cmd.append("--coalesce-tail")
            run_all50.main(cmd)
            profile = run_layout_plan.read_profile(path)
            send(stream, type="done", index=index)
            if receive(stream, "complete").get("index") != index:
                raise ValueError("Phone completion index mismatch")
            profiles.append(profile)
            dirs.append(path)
            metadata["profiles"].append(str(path))
            metadata["pilots"].append(dict(layout=layout, elapsed_ms=(time.perf_counter()-pilot_start)*1000))
            record()
        receive(stream, "finished")
    # Phone weights/processes are already released. Only the CPU scorer runs.
    measured = measured_mbps(profiles, a.hidden)
    bandwidth = measured if a.bandwidth_mbps is None else a.bandwidth_mbps
    metadata.update(status="planning", calibration_ms=(time.perf_counter()-calibration_start)*1000,
                    measured_link_mbps=measured, bandwidth_mbps=bandwidth,
                    bandwidth_source="measured" if a.bandwidth_mbps is None else "user_nominal")
    record()
    print(f"AUTO_PLAN measured_link_mbps={measured:.2f}; offline search starts", flush=True)
    args = ["--exe", str(a.planner_exe), "--profile-dirs", *map(str, dirs),
            "--out", str(a.out / "plan"), "--bandwidth-mbps", str(bandwidth),
            "--layers", str(a.layers), "--hidden", str(a.hidden),
            "--phone-min", str(a.phone_min), "--phone-max", str(phone_max),
            "--gpu-window-max", str(gpu_max), "--sessions", str(config["sessions"]),
            "--htp-mapping", config["htp_mapping"], "--cycles-min", str(a.cycles_min),
            "--cycles-max", str(a.cycles_max), "--extra-windows", str(a.extra_windows),
            "--lengths", *map(str, a.lengths), "--layout-screen", a.layout_screen,
            "--pipeline-refine", a.pipeline_refine, "--refine-rounds", str(a.refine_rounds),
            "--refine-radius", str(a.refine_radius)]
    plan_start = time.perf_counter()
    run_layout_plan.main(args)
    metadata.update(status="complete", offline_plan_ms=(time.perf_counter()-plan_start)*1000,
                    result=str(a.out / "plan" / "layout-plan.json"))
    record()


def existing_file(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"File not found: {path}")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode", required=True)
    for role in ("phone", "pc"):
        p = modes.add_parser(role)
        p.add_argument("--exe", required=True, type=existing_file)
        p.add_argument("--model", required=True, type=existing_file)
        p.add_argument("--layers", type=int, default=64)
        p.add_argument("--control-port", type=int, default=50053)
        p.add_argument("--token", help="One-time pairing token; phone generates one if omitted, PC prompts")
        p.add_argument("--timeout", type=float, default=3600, help="Control/preload timeout in seconds")
        p.add_argument("--threads", type=int, default=6 if role == "phone" else 8)
        if role == "phone":
            p.add_argument("--bind", default="0.0.0.0")
            p.add_argument("--port", type=int, default=50052)
            p.add_argument("--layouts", nargs="+", help="Locally authorized pilot layouts; default documented 32B pilots")
            p.add_argument("--sessions", type=int, default=4)
            p.add_argument("--htp-mapping", choices=("legacy", "rpc"), default="legacy")
            chunks = p.add_mutually_exclusive_group()
            chunks.add_argument("--coalesce-tail", action="store_true")
            chunks.add_argument("--adaptive-chunks", action="store_true")
            p.add_argument("--log-dir", type=Path)
        else:
            p.add_argument("--ip", required=True)
            p.add_argument("--prompts", type=Path, required=True)
            p.add_argument("--planner-exe", type=existing_file, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--hidden", type=int, default=5120)
            p.add_argument("--bandwidth-mbps", type=float)
            p.add_argument("--phone-min", type=int, default=8)
            p.add_argument("--phone-max", type=int)
            p.add_argument("--gpu-window-max", type=int)
            p.add_argument("--cycles-min", type=int, default=1)
            p.add_argument("--cycles-max", type=int, default=6)
            p.add_argument("--extra-windows", type=int, default=1)
            p.add_argument("--lengths", type=int, nargs="+", default=list(run_layout_plan.LENGTHS))
            p.add_argument("--layout-screen", choices=("bound", "none", "balance", "work"), default="bound")
            run_layout_plan.refinement_options(p, "full")
    a = ap.parse_args(argv)
    if not (1 <= a.layers <= 1024 and 1 <= a.threads <= 256 and
            1 <= a.control_port <= 65535 and math.isfinite(a.timeout) and a.timeout > 0):
        ap.error("Invalid layer, thread, control port or timeout setting")
    if a.mode == "phone":
        if not a.layouts:
            if a.layers != 64:
                ap.error("Non-64-layer models require --layouts")
            a.layouts = DEFAULT_32B
        if not (1 <= a.sessions <= 16 and 1 <= a.port <= 65535 and a.port != a.control_port):
            ap.error("Invalid session or port setting")
        validate_layouts(a.layouts, a.layers)
        serve_phone(a)
    else:
        if not (1 <= a.hidden <= 65536 and 1 <= a.cycles_min <= a.cycles_max <= 16 and
                0 <= a.extra_windows <= 2 and 1 <= a.phone_min < a.layers and
                (a.bandwidth_mbps is None or math.isfinite(a.bandwidth_mbps) and a.bandwidth_mbps > 0) and
                all(32 <= n <= 4096 for n in a.lengths) and len(set(a.lengths)) == len(a.lengths)):
            ap.error("Invalid planner search settings")
        if a.out.exists():
            ap.error("Use a fresh --out directory")
        # Keep the same CPU-resident reusable Bank path as the offline profiles.
        os.environ["LLAMA_DUAL_BANK_REUSE"] = "1"
        run_pc(a)


if __name__ == "__main__":
    main()
