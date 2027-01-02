"""Run ShareGPT50 with calibrated fixed-layout planning or historical replay."""
import argparse
from contextlib import contextmanager
import csv
import json
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from chunk_policy import profile_widths

LAYOUT = "G7,P4,G7,P4,G8,P5,G7,P4,G7,P4,G7"
HERE = Path(__file__).resolve().parent
DEFAULT_HISTORY = HERE / "sharegpt50-historical.csv"
PLANNER_SCORES = {"wo-dag": "LINEAR_SUM_NO_QUEUE", "serial-sum": "SERIAL_SUM",
                  "resource-bound": "RESOURCE_BOUND", "pipeline-bound": "PIPELINE_BOUND"}
RUNTIME_ABLATIONS = ("full", "wo-multi-cycle", "wo-async-prefetch", "wo-drain-first", "wo-gpu-weight-streaming")
EXPECTED = {f"prompt_{g}_{i:02}.txt" for g in (0, 128, 256, 512, 1024) for i in range(1, 11)}


def load_history(path, expected_layout=LAYOUT):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            r = {k.lower(): v for k, v in raw.items()}
            name = Path((r.get("prompt_file") or r.get("prompt") or "").replace(chr(92), "/")).name
            layout = r.get("runtime_layout") or r.get("layout")
            if r.get("status") != "PASS" or layout != expected_layout or name not in EXPECTED:
                raise ValueError(f"Invalid historical row (status/layout/name): {name}")
            xg = int(r.get("runtime_xg") or r["actual_xg"])
            xp = int(r.get("runtime_xp") or r["actual_xp"])
            if not (1 <= xg <= 2048 and 1 <= xp <= 2048):
                raise ValueError(f"Invalid actual chunks: {name}")
            rows.append(dict(prompt=name, xg=xg, xp=xp, old_tokens=int(r["prompt_n"]),
                             old_tps=float(r["prefill_tps"]), old_ms=float(r.get("prefill_ms") or r["prompt_ms"])))
    if len(rows) != 50 or {r["prompt"] for r in rows} != EXPECTED:
        raise ValueError("Expected 50 distinct historical prompts")
    # Historical sweep uses the longest anchor first, then ascending groups.
    rows.sort(key=lambda r: (r["prompt"] != "prompt_1024_10.txt",
                             int(r["prompt"].split("_")[1]), r["prompt"]))
    return rows


def prompt_inputs(rows, prompts):
    files = list(Path(prompts).rglob("prompt_*.txt"))
    inputs = {}
    for row in rows:
        matches = [f for f in files if f.name == row["prompt"]]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous prompt: " + row["prompt"])
        # Same newline/BOM normalization as the historical Python HTTP client.
        inputs[row["prompt"]] = matches[0].read_text(encoding="utf-8-sig").encode("utf-8")
    return inputs


def prepare(out, rows, inputs):
    jobs = out / "prompts"
    jobs.mkdir()
    lines = []
    for i, row in enumerate(rows, 1):
        file = jobs / f"{i:03d}.txt"
        file.write_bytes(inputs[row["prompt"]])
        lines.append(f"{row['xg']}\t{row['xp']}\t{file.resolve()}\n")
    manifest = out / "manifest.tsv"
    manifest.write_text("".join(lines), encoding="utf-8")
    return manifest


def summarize(row, metrics, index):
    tokens = int(metrics["tokens"])
    if row.get("adaptive"):
        if int(metrics["tried"]) < 1 or float(metrics["predicted_ms"]) <= 0:
            raise ValueError("Missing live DAG selection")
        wall = float(metrics["prefill_ms"])
        plan = float(metrics["planner_ms"])
        if tokens <= 0 or wall <= 0:
            raise ValueError("Invalid prefill")
        return dict(index=index, prompt=row["prompt"], status="PASS", prompt_n=tokens,
                    runtime_layout=row["layout"], runtime_xg=int(metrics["xg"]), runtime_xp=int(metrics["xp"]),
                    xg=int(metrics["xg"]), xp=int(metrics["xp"]),
                    requested_xg=int(metrics.get("requested_xg", metrics["xg"])),
                    requested_xp=int(metrics.get("requested_xp", metrics["xp"])), planner_ms=plan, tried=int(metrics["tried"]),
                    predicted_ms=float(metrics["predicted_ms"]), prefill_ms=wall, prefill_tps=float(metrics["tps"]),
                    prefill_with_plan_ms=wall + plan, prefill_with_plan_tps=1000*tokens/(wall+plan),
                    preload_plus_prefill_ms=float(metrics["preload_plus_prefill_ms"]),
                    bank_wait_ms=float(metrics["bank_wait_ms"]), load_sum_ms=float(metrics["load_sum_ms"]),
                    first_id=int(metrics["first_id"]))
    if (int(metrics["xg"]), int(metrics["xp"])) != (row["xg"], row["xp"]):
        raise ValueError("Runtime chunks disagree with historical plan")
    wall = float(metrics["prefill_ms"])
    plus = float(metrics["preload_plus_prefill_ms"])
    tps = float(metrics["tps"])
    if tokens <= 0 or wall <= 0 or plus < wall:
        raise ValueError("Invalid timing summary")
    return dict(index=index, prompt=row["prompt"], status="PASS", prompt_n=tokens, old_prompt_n=row["old_tokens"],
                token_count_match=int(tokens == row["old_tokens"]), xg=row["xg"], xp=row["xp"],
                prefill_ms=wall, prefill_tps=tps, preload_plus_prefill_ms=plus,
                preload_plus_prefill_tps=tokens * 1000 / plus, pc_cold_ms=float(metrics["pc_cold_ms"]),
                bank_wait_ms=float(metrics["bank_wait_ms"]), load_sum_ms=float(metrics["load_sum_ms"]),
                first_id=int(metrics["first_id"]), old_prefill_ms=row["old_ms"], old_prefill_tps=row["old_tps"],
                throughput_ratio=tps / row["old_tps"])


def prepare_profile_replay(a, rows, out, sources=None):
    """Validate recorded CYCLE_SAMPLE rows and preserve their source copies."""
    if sources is None:
        sources = [Path(a.profile_jsonl)]
        if a.profile_short_jsonl:
            sources.append(Path(a.profile_short_jsonl))
    regions = a.layout.split(",")
    gpu = [i for i, r in enumerate(regions) if r.startswith("G")]
    widths = profile_widths(a.coalesce_tail, getattr(a, "adaptive_chunks", False))
    lines = [f"{a.layout} {len(sources)} {len(rows)}"]
    provenance = []
    for source_i, source in enumerate(sources):
        raw = source.read_bytes()
        samples = {}
        calibrations = []
        for line in raw.decode("utf-8-sig").splitlines():
            item = json.loads(line)
            if "region" not in item:
                calibrations.append(int(item["samples"]))
                continue
            w, r = int(item["width"]), int(item["region"])
            if w not in widths or not 0 <= r < len(regions) or (w, r) in samples:
                raise ValueError(f"Invalid/duplicate profile sample {source}: width={w}, region={r}")
            c, link, refill = (float(item[k]) for k in ("compute_ms", "link_ms", "refill_ms"))
            if not all(math.isfinite(v) for v in (c, link, refill)) or c <= 0 or link <= 0 or refill < 0:
                raise ValueError(f"Invalid profile timing in {source}")
            samples[w, r] = (c, link, refill)
        if len(samples) != len(widths)*len(regions) or calibrations != [len(widths)]:
            raise ValueError(f"Incomplete or incompatible calibration: {source}")
        lines.append(str(len(widths)))
        for w in widths:
            v = [samples[w, r] for r in range(len(regions))]
            if any(t[1] != v[0][1] for t in v):
                raise ValueError(f"Inconsistent link sample: {source}, width={w}")
            lines.append(" ".join(map(str, [w, v[0][1]] + [t[0] for t in v])))
        refills = [sum(samples[w, r][2] for w in widths)/len(widths) for r in gpu]
        if any(v <= 0 for v in refills):
            raise ValueError(f"Invalid GPU refill samples: {source}")
        lines.append(" ".join(map(str, refills)))
        name = f"planning-profile-{source_i}.jsonl"
        (out / name).write_bytes(raw)
        provenance.append(dict(id=source_i, source=str(source.resolve()), file=name,
                               sha256=hashlib.sha256(raw).hexdigest()))
    ids = [int(len(sources) == 2 and row["prompt"].split("_")[1] in ("0", "128")) for row in rows]
    lines.append(" ".join(map(str, ids)))
    replay = out / "profile-replay.tsv"
    replay.write_text("\n".join(lines) + "\n", encoding="ascii")
    (out / "profile-replay.json").write_text(json.dumps(dict(profiles=provenance,
        layout=a.layout, requests=[dict(prompt=r["prompt"], profile_id=i) for r, i in zip(rows, ids)],
        note="Live calibration is warmup only; selection uses the recorded profile."), indent=2), encoding="utf-8")
    return replay, ids


def atomic_write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


@contextmanager
def run_lock(out):
    # OS releases the lock even if the PC process is killed.
    with (out / "run.lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("Output directory is already in use; stop the previous PC run") from e
        yield


def file_identity(path):
    p = Path(shutil.which(str(path)) or path).resolve()
    if not p.is_file():
        return dict(path=str(p))
    st = p.stat()
    return dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns)


def run_config(a, inputs):
    options = ("layout", "planner", "runtime_ablation", "planner_ablation", "banks", "resident",
               "mmap", "coalesce_tail", "window", "backend", "delay", "ip", "port", "native_prefix_ngl")
    config = {k: getattr(a, k) for k in options}
    if getattr(a, "adaptive_chunks", False):
        config["adaptive_chunks"] = True
    config.update(threads=a.threads or 8, model=file_identity(a.model), exe=file_identity(a.exe),
                  bank_reuse=os.getenv("LLAMA_DUAL_BANK_REUSE", "1"),
                  profiles=[hashlib.sha256(Path(path).read_bytes()).hexdigest()
                            for path in (a.profile_jsonl, a.profile_short_jsonl) if path])
    return dict(config=config, prompts={name: hashlib.sha256(data).hexdigest()
                                       for name, data in inputs.items()})


def read_completed(out, rows, a):
    # JSONL is the authoritative checkpoint. A missing final newline means
    # that record was interrupted; rerun it rather than trusting partial data.
    path = out / "requests.jsonl"
    if not path.exists():
        if (out / "requests.csv").exists() and (out / "requests.csv").stat().st_size:
            raise ValueError("Missing requests.jsonl; cannot safely resume from CSV alone")
        return []
    results = []
    lines = path.read_bytes().splitlines(keepends=True)
    for i, line in enumerate(lines):
        if not line.endswith(b"\n") and i == len(lines) - 1:
            print("Ignoring incomplete last JSONL record", flush=True)
            break
        r = json.loads(line)
        if (i >= len(rows) or r.get("index") != i + 1 or r.get("prompt") != rows[i]["prompt"] or
                r.get("status") != "PASS" or r.get("runtime_layout", a.layout) != a.layout):
            raise ValueError("Invalid completed request at index " + str(i + 1))
        if any(not math.isfinite(float(r[k])) or float(r[k]) <= 0
               for k in ("prompt_n", "prefill_ms", "prefill_tps", "xg", "xp")):
            raise ValueError("Invalid completed request metrics at index " + str(i + 1))
        if (r.get("runtime_ablation", "full") != a.runtime_ablation or
                r.get("planner_ablation", "full") != a.planner_ablation):
            raise ValueError("Completed request ablation mismatch")
        if not a.planner and (r["xg"], r["xp"]) != (rows[i]["xg"], rows[i]["xp"]):
            raise ValueError("Historical chunk checkpoint mismatch")
        if results and set(r) != set(results[0]):
            raise ValueError("Inconsistent completed request fields")
        results.append(r)
    return results


def rebuild_checkpoints(out, results):
    # Recover the CSV if interrupted between JSONL and CSV writes.
    atomic_write(out / "requests.jsonl", "".join(json.dumps(r) + "\n" for r in results).encode("utf-8"))
    path = out / "requests.csv"
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        if results:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    os.replace(tmp, path)


def validate_resume(out, rows, inputs, a, config, plan_path, completed):
    if not plan_path.exists():
        raise ValueError("Missing original job plan; use a new output directory")
    saved = json.loads(plan_path.read_text(encoding="utf-8"))
    if saved != rows[:len(saved)]:
        raise ValueError("Resume requires the same job plan and a limit no smaller than the original")
    config_path = out / "run-config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old["config"] != config["config"] or any(config["prompts"].get(k) != v for k, v in old["prompts"].items()):
            raise ValueError("Resume configuration or prompt contents changed")
    else:
        # Legacy runs lack a complete configuration snapshot. Verify the
        # immutable prompt copies and the options recorded in their logs.
        for i, row in enumerate(saved, 1):
            if (out / "prompts" / f"{i:03d}.txt").read_bytes() != inputs[row["prompt"]]:
                raise ValueError("Original prompt contents changed")
        markers = {}
        names = ("CYCLE_RUNTIME_ABLATION ", "CYCLE_PLAN role=cycle-pc", "CYCLE_WEIGHT_SOURCE ",
                 "CYCLE_TAIL_COALESCE ", "CYCLE_PLANNER_ABLATION ", "CYCLE_CHUNK_POLICY ")
        if (out / "pc.log").exists():
            with (out / "pc.log").open(encoding="utf-8", errors="replace") as log:
                for line in log:
                    for name in names:
                        if name in line:
                            markers[name] = dict(re.findall(r"(\w+)=([^\s]+)", line))
        def marker(name):
            return [markers[name]] if name in markers else []
        for name, fields in (
            ("CYCLE_RUNTIME_ABLATION ", dict(mode=a.runtime_ablation)),
            ("CYCLE_PLAN role=cycle-pc", dict(layout=a.layout, banks=str(a.banks), window=str(a.window))),
            ("CYCLE_WEIGHT_SOURCE ", dict(resident=str(a.resident), mmap=str(int(a.mmap)))),
        ):
            for record in marker(name):
                if any(record.get(k) != v for k, v in fields.items()):
                    raise ValueError("Legacy resume configuration mismatch: " + name)
        if completed and bool(marker("CYCLE_TAIL_COALESCE ")) != a.coalesce_tail:
            raise ValueError("Legacy resume tail coalescing mismatch")
        if completed and bool(marker("CYCLE_CHUNK_POLICY ")) != getattr(a, "adaptive_chunks", False):
            raise ValueError("Legacy resume adaptive chunk policy mismatch")
        if completed and bool(marker("CYCLE_PLANNER_ABLATION ")) != (a.planner_ablation != "full"):
            raise ValueError("Legacy resume planner ablation mismatch")
        if completed and (out / "profile-replay.json").exists() != bool(a.profile_jsonl):
            raise ValueError("Resume requires the original recorded-profile arguments")
        print("WARNING: legacy run has no config snapshot; confirm model, binary, device and network are unchanged", flush=True)
    if a.profile_jsonl:
        paths = [Path(x) for x in (a.profile_jsonl, a.profile_short_jsonl) if x]
        metadata = out / "profile-replay.json"
        if metadata.exists():
            recorded = json.loads(metadata.read_text(encoding="utf-8"))["profiles"]
            if [r["sha256"] for r in recorded] != config["config"]["profiles"]:
                raise ValueError("Recorded planner profile list changed")
        for i, path in enumerate(paths):
            original = out / f"planning-profile-{i}.jsonl"
            if original.exists() and original.read_bytes() != path.read_bytes():
                raise ValueError("Recorded planner profile changed")


def choose_attempt(out):
    for i in range(1, 10000):
        attempt = out / f"resume-{i:03d}"
        if not attempt.exists():
            attempt.mkdir()
            return attempt
    raise RuntimeError("Too many resume attempts")


def run_pc(a, rows):
    root = Path(a.out or ("dual-all50-" + time.strftime("%Y%m%d-%H%M%S"))).resolve()
    if a.resume:
        if not root.is_dir():
            raise ValueError("--resume requires an existing output directory")
    else:
        root.mkdir(parents=True, exist_ok=False)
    with run_lock(root):
        run_pc_locked(a, rows, root)


def run_pc_locked(a, all_rows, root):
    inputs = prompt_inputs(all_rows, a.prompts)
    config = run_config(a, inputs)
    plan_name = "jobs.json" if a.planner else "chunk-plan.json"
    plan_path = root / plan_name
    original_count = len(all_rows)
    previous = []
    if a.resume:
        previous = read_completed(root, all_rows, a)
        validate_resume(root, all_rows, inputs, a, config, plan_path, previous)
        if len(previous) == original_count:
            rebuild_checkpoints(root, previous)
            write_summary(a, previous, root)
            return
        if previous and a.planner and a.runtime_ablation != "full":
            raise ValueError("Resuming live planning currently requires the Full runtime (recorded calibration replay)")
        out = choose_attempt(root)
        rebuild_checkpoints(root, previous)
        (root / "summary.csv").unlink(missing_ok=True)
    else:
        out = root
    offset = len(previous)
    rows = all_rows[offset:]
    print(f"Starting at prompt {offset + 1}/{original_count}; {offset} already complete", flush=True)
    manifest = prepare(out, rows, inputs)
    atomic_write(plan_path, json.dumps(all_rows, indent=2).encode("utf-8"))
    atomic_write(root / "run-config.json", json.dumps(config, indent=2).encode("utf-8"))
    if out != root:
        (out / plan_name).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        (out / "resume.json").write_text(json.dumps(dict(offset=offset, target=original_count), indent=2), encoding="utf-8")
    # Preserve the original calibration for subsequent Full live-planner
    # attempts. It is replayed for selection; the runtime still warms up.
    locked_profile = root / "resume-calibration.jsonl"
    replay_sources = None
    if previous and a.planner and not a.profile_jsonl:
        replay_sources = [locked_profile if locked_profile.exists() else root / "profile.jsonl"]
    env = dict(os.environ, LLAMA_DUAL_PLANNER=str(int(a.planner)), LLAMA_DUAL_WINDOW=str(a.window), LLAMA_DUAL_TIMING="0",
               LLAMA_DUAL_COALESCE_TAIL=str(int(a.coalesce_tail)), LLAMA_DUAL_RESIDENT_WEIGHTS=str(a.resident),
               LLAMA_DUAL_ADAPTIVE_CHUNKS=str(int(a.adaptive_chunks)),
               LLAMA_DUAL_MMAP=str(int(a.mmap)), LLAMA_DUAL_SWEEP_DELAY=str(a.delay),
               LLAMA_DUAL_RUNTIME_ABLATION=a.runtime_ablation, LLAMA_DUAL_PLANNER_ABLATION=a.planner_ablation)
    env.pop("LLAMA_DUAL_PROFILE_REPLAY", None)
    replay_ids = None
    if a.profile_jsonl or replay_sources:
        replay, replay_ids = prepare_profile_replay(a, rows, out, replay_sources)
        env["LLAMA_DUAL_PROFILE_REPLAY"] = str(replay)
        if replay_sources and not locked_profile.exists():
            atomic_write(locked_profile, replay_sources[0].read_bytes())
    native = a.runtime_ablation == "wo-gpu-weight-streaming"
    if native:
        env["LLAMA_DUAL_NATIVE_PREFIX_NGL"] = str(a.native_prefix_ngl)
    if a.runtime_ablation != "full":
        (out / "runtime-ablation.json").write_text(json.dumps(dict(
            mode=a.runtime_ablation, layout=a.layout, history=str(a.history) if not a.planner else None,
            planner=a.planner, banks=a.banks, resident=a.resident, mmap=a.mmap,
            coalesce_tail=a.coalesce_tail, window=a.window,
            **(dict(history_layout=a.history_layout, native_prefix_ngl=a.native_prefix_ngl,
                    weight_streaming=False, operator_offload=True) if native else {})), indent=2), encoding="utf-8")
    if a.planner_ablation != "full":
        (out / "planner-ablation.json").write_text(json.dumps(dict(
            mode=a.planner_ablation, scoring=PLANNER_SCORES[a.planner_ablation], event_simulation=False,
            runtime_ablation=a.runtime_ablation, layout=a.layout, banks=a.banks,
            window=a.window, resident=a.resident, mmap=a.mmap, coalesce_tail=a.coalesce_tail,
            profile="recorded" if a.profile_jsonl else "resume-calibration" if replay_sources else "live",
            candidates="full"), indent=2), encoding="utf-8")
    # Remove stale debug instrumentation and the single-request chunk override.
    for key in ("GGML_SCHED_DEBUG", "GGML_OP_OFFLOAD_MIN_BATCH", "LLAMA_DUAL_CHUNK", "LLAMA_DUAL_DECODE_TOKENS"):
        env.pop(key, None)
    cmd = [a.exe, "cycle-pc-sweep", a.model, a.layout, a.ip, str(a.port), str(a.threads or 8), a.backend,
           str(a.banks), str(manifest)]
    print("Output:", out, flush=True)
    print("Command:", subprocess.list2cmdline(cmd), flush=True)
    results = []
    with (out / "pc.log").open("wb") as log, (root / "requests.csv").open("a", newline="", encoding="utf-8") as table, \
            (root / "requests.jsonl").open("a", encoding="utf-8") as records:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        writer = None
        selection = {}
        mode_verified = a.runtime_ablation == "full"
        planner_verified = a.planner_ablation == "full"
        policy_verified = not a.adaptive_chunks
        seeds = {}
        native_verified = not native
        native_loads = 0
        native_contexts = 0
        calibration_samples = 0
        replay_seen = set()
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                text = line.decode("utf-8", errors="replace")
                if "CYCLE_SAMPLE " in text or "CYCLE_CALIBRATION " in text:
                    with (out / "profile.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(dict(re.findall(r"(\w+)=([^\s]+)", text))) + "\n")
                if "CYCLE_CALIBRATION " in text:
                    calibration_samples = int(dict(re.findall(r"(\w+)=([^\s]+)", text))["samples"])
                if "CYCLE_CHUNK_POLICY " in text:
                    policy_verified = a.adaptive_chunks and "mode=adaptive" in text
                if "CYCLE_CHUNK_SEEDS " in text:
                    seeds = dict(re.findall(r"(\w+)=([^\s]+)", text))
                if "CYCLE_RUNTIME_ABLATION " in text:
                    mode = dict(re.findall(r"(\w+)=([^\s]+)", text))["mode"]
                    if mode != a.runtime_ablation:
                        raise RuntimeError("Runtime ablation mode mismatch")
                    mode_verified = True
                if "CYCLE_PLANNER_ABLATION " in text:
                    pm = dict(re.findall(r"(\w+)=([^\s]+)", text))
                    if (pm.get("mode") != a.planner_ablation or
                            pm.get("scoring") != PLANNER_SCORES.get(a.planner_ablation) or pm.get("event_simulation") != "0"):
                        raise RuntimeError("Planner ablation mode mismatch")
                    planner_verified = True
                if "CYCLE_NATIVE_GPG " in text:
                    placement = dict(re.findall(r"(\w+)=([^\s]+)", text))
                    if native:
                        prefix, phone, tail = (int(x[1:]) for x in a.layout.split(","))
                        gpu = a.native_prefix_ngl + (tail if a.backend == "cuda" else 0)
                        if (int(placement["cpu_layers"]), int(placement["gpu_layers"]),
                                int(placement["phone_layers"]), int(placement["banks"])) != (prefix + tail - gpu, gpu, phone, 0):
                            raise RuntimeError("Native GPG placement mismatch")
                        native_verified = True
                if native:
                    if "CYCLE_NATIVE_LOAD " in text:
                        native_loads += 1
                    if "CYCLE_NATIVE_PC_CONTEXT " in text:
                        if "op_offload=1" not in text:
                            raise RuntimeError("Native GPG operator offload is disabled")
                        native_contexts += 1
                    if any(m in text for m in ("CYCLE_LOAD ", "CYCLE_BANK_CAPACITY ", "DUAL_WEIGHT_COPY ")):
                        raise RuntimeError("Unexpected Native GPG streaming weights")
                if "CYCLE_PROFILE_REPLAY " in text:
                    m = dict(re.findall(r"(\w+)=([^\s]+)", text))
                    idx = int(m["index"]) - 1
                    if replay_ids is None or idx != len(results) or idx in replay_seen or int(m["profile"]) != replay_ids[idx]:
                        raise RuntimeError("Recorded profile selection mismatch")
                    replay_seen.add(idx)
                if "CYCLE_SELECT " in text:
                    selection = dict(re.findall(r"(\w+)=([^\s]+)", text))
                if any(m in text for m in ("CYCLE_CHUNK_POLICY ", "CYCLE_CHUNK_SEEDS ", "CYCLE_REQUEST role=pc ", "CYCLE_SELECT ", "CYCLE_PROFILE_REPLAY ", "CYCLE_CALIBRATION ", "CYCLE_TAIL_COALESCE ", "CYCLE_WEIGHT_SOURCE ", "CYCLE_RUNTIME_ABLATION ", "CYCLE_NATIVE_GPG ", "CYCLE_PLANNER_ABLATION ")):
                    print(text.strip(), flush=True)
                if "CYCLE_DONE pc " not in text:
                    continue
                if not mode_verified or not native_verified:
                    raise RuntimeError("Native binary did not report runtime ablation; rebuild llama-dual")
                if not planner_verified:
                    raise RuntimeError("Native binary did not report planner ablation; rebuild llama-dual")
                if not policy_verified or (a.adaptive_chunks and calibration_samples != len(profile_widths(adaptive=True))):
                    raise RuntimeError("Adaptive chunk policy or calibration missing; rebuild llama-dual")
                i = len(results)
                if i >= len(rows):
                    raise RuntimeError("Too many completions")
                metrics = dict(re.findall(r"(\w+)=([^\s]+)", text))
                if selection:
                    if int(selection["index"]) != i + 1:
                        raise RuntimeError("Planner selection/completion mismatch")
                    for key in ("requested_xg", "requested_xp"):
                        if key in selection:
                            metrics[key] = selection[key]
                    selection = {}
                result = summarize(rows[i], metrics, offset + i + 1)
                if a.adaptive_chunks:
                    if int(seeds.get("index", 0)) != i + 1:
                        raise RuntimeError("Missing adaptive chunk seeds")
                    result.update(gpu_chunk_seed=int(seeds["gpu"]), phone_chunk_seed=int(seeds["phone"]))
                    seeds = {}
                if replay_ids is not None:
                    if i not in replay_seen:
                        raise RuntimeError("Recorded profile not used; rebuild llama-dual")
                    if a.profile_jsonl:
                        result["planning_profile_id"] = replay_ids[i]
                if a.runtime_ablation != "full":
                    result.update(runtime_ablation=a.runtime_ablation, runtime_layout=a.layout,
                                  runtime_xg=int(metrics["xg"]), runtime_xp=int(metrics["xp"]))
                    if not a.planner and not result["token_count_match"]:
                        raise RuntimeError("Ablation prompt token count differs from Full Cycle")
                if native:
                    if (int(metrics["banks"]) != 0 or float(metrics["bank_wait_ms"]) != 0 or
                            native_loads != 2 or native_contexts != 2 * (i + 1 + calibration_samples) or
                            (a.planner and calibration_samples <= 0)):
                        raise RuntimeError("Unexpected Native GPG load/context activity")
                    result.update(native_cpu_layers=int(placement["cpu_layers"]),
                                  native_gpu_layers=int(placement["gpu_layers"]),
                                  native_phone_layers=int(placement["phone_layers"]),
                                  native_prefix_ngl=a.native_prefix_ngl)
                if a.planner_ablation != "full":
                    result.update(planner_ablation=a.planner_ablation, planner_scoring=PLANNER_SCORES[a.planner_ablation])
                if previous and set(result) != set(previous[0]):
                    raise RuntimeError("Resume request schema mismatch")
                if a.planner and a.runtime_ablation == "full" and not a.profile_jsonl and offset == 0 and i == 0:
                    atomic_write(locked_profile, (out / "profile.jsonl").read_bytes())
                if writer is None:
                    writer = csv.DictWriter(table, fieldnames=list(previous[0] if previous else result))
                    if not previous:
                        writer.writeheader()
                records.write(json.dumps(result) + "\n")
                records.flush()
                writer.writerow(result)
                table.flush()
                results.append(result)
                print(f"[{offset+i+1:02d}/{original_count}] {result['prompt']} "
                      f"n={result['prompt_n']} XG={result['xg']} XP={result['xp']} "
                      f"{result['prefill_tps']:.3f} tok/s "
                      f"planner_ms={result.get('planner_ms', 'replay')}", flush=True)
            rc = proc.wait()
            if rc or len(results) != len(rows):
                raise RuntimeError(f"Failed/incomplete sweep: {offset+len(results)}/{original_count}, rc={rc}; see {out/'pc.log'}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    write_summary(a, previous + results, root)


def write_summary(a, results, out):
    groups = sorted({r["prompt"].split("_")[1] for r in results}, key=int)
    stats = []
    for group in ["all"] + groups:
        selected = [r for r in results if group == "all" or r["prompt"].split("_")[1] == group]
        if a.planner:
            n = len(selected)
            total = sum(r["prompt_n"] for r in selected)
            stats.append(dict(group=group, count=n, mean_tps=sum(r["prefill_tps"] for r in selected)/n,
                              weighted_tps=1000*total/sum(r["prefill_ms"] for r in selected),
                              weighted_tps_with_plan=1000*total/sum(r["prefill_with_plan_ms"] for r in selected),
                              mean_planner_ms=sum(r["planner_ms"] for r in selected)/n))
            continue
        stats.append(dict(group=group, count=len(selected), token_count_matches=sum(r["token_count_match"] for r in selected),
                          mean_tps=sum(r["prefill_tps"] for r in selected) / len(selected),
                          weighted_tps=1000 * sum(r["prompt_n"] for r in selected) / sum(r["prefill_ms"] for r in selected),
                          weighted_tps_with_preload=1000 * sum(r["prompt_n"] for r in selected) /
                          sum(r["preload_plus_prefill_ms"] for r in selected),
                          mean_old_tps=sum(r["old_prefill_tps"] for r in selected) / len(selected)))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    print(f"PASS {len(results)}/{len(results)}; {out/'summary.csv'}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "pc", "phone"])
    p.add_argument("--history")
    p.add_argument("--history-layout", help="Full Cycle layout for Native GPG chunk replay")
    p.add_argument("--native-prefix-ngl", type=int, help="Number of GPU blocks at the end of the native PC prefix")
    p.add_argument("--runtime-ablation", choices=RUNTIME_ABLATIONS, default="full",
                   help="Opt-in PC runtime ablation; scheduling modes require Full Cycle history")
    p.add_argument("--planner-ablation", choices=("full", *PLANNER_SCORES), default="full",
                   help="Score by legacy approximation, exact serial work or a lower bound; keeps Full Cycle runtime")
    p.add_argument("--layout", default=LAYOUT)
    p.add_argument("--planner", action="store_true", help="Calibrate on first prompt and choose XG/XP per request")
    p.add_argument("--profile-jsonl", help="Recorded Full Cycle calibration, used instead of live samples for planning")
    p.add_argument("--profile-short-jsonl", help="Optional separate recorded calibration for prompt groups 0 and 128")
    chunk_modes = p.add_mutually_exclusive_group()
    chunk_modes.add_argument("--coalesce-tail", action="store_true", help="Use legacy small-tail coalescing before DAG selection")
    chunk_modes.add_argument("--adaptive-chunks", action="store_true",
                             help="Measure dense width samples and compare dynamic raw/merged candidates")
    p.add_argument("--plan", default="chunk-plan.json")
    p.add_argument("--prompts", default=r"E:\llama\datasets\sharegpt\sharegpt50_short")
    p.add_argument("--exe", default="./llama-dual")
    p.add_argument("--model")
    p.add_argument("--ip", default="10.169.55.47")
    p.add_argument("--port", type=int, default=50052)
    p.add_argument("--window", type=int, default=16, choices=range(1, 17))
    p.add_argument("--banks", type=int, default=2, choices=(0, 1, 2))
    p.add_argument("--resident", type=int, choices=(0, 1), help="CPU-resident weights (default 1, or 0 with --mmap)")
    p.add_argument("--mmap", action="store_true", help="Use normal PC GGUF mmap; disable CPU-resident weights")
    p.add_argument("--delay", type=int, default=5, choices=range(121))
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--sessions", type=int, default=4)
    p.add_argument("--threads", type=int, choices=range(1, 257))
    p.add_argument("--limit", type=int, default=50, choices=range(1, 51))
    p.add_argument("--out")
    p.add_argument("--resume", action="store_true", help="Resume completed prompts in the same PC output directory")
    a = p.parse_args(argv)
    if a.resume and (a.mode != "pc" or not a.out):
        p.error("--resume requires pc mode and the original --out directory")
    native = a.runtime_ablation == "wo-gpu-weight-streaming"
    if native:
        if a.mode != "pc" or a.banks != 0 or a.mmap or a.resident == 1 or a.coalesce_tail:
            p.error("Native GPG requires pc --banks 0, no mmap/resident cache/tail coalescing")
        if a.planner:
            if a.history or a.history_layout:
                p.error("Native GPG live planning cannot replay history")
        elif not a.history or not a.history_layout:
            p.error("Native GPG requires --planner or --history and --history-layout")
        if not re.fullmatch(r"G[1-9][0-9]*,P[1-9][0-9]*,G[1-9][0-9]*", a.layout):
            p.error("Native GPG requires layout G<pc_prefix>,P<phone>,G<pc_suffix>")
        prefix, phone, tail = (int(x[1:]) for x in a.layout.split(","))
        if not a.planner:
            if not re.fullmatch(r"G[1-9][0-9]*(?:,P[1-9][0-9]*,G[1-9][0-9]*)+", a.history_layout):
                p.error("Invalid Full Cycle history layout")
            history_parts = a.history_layout.split(",")
            if (sum(int(x[1:]) for x in history_parts if x[0] == "G"),
                    sum(int(x[1:]) for x in history_parts if x[0] == "P")) != (prefix + tail, phone):
                p.error("Native GPG must retain Full Cycle's total PC/phone layer counts")
        if a.native_prefix_ngl is None:
            a.native_prefix_ngl = int(a.backend == "cuda")
        if not 0 <= a.native_prefix_ngl < prefix or (a.backend == "cpu" and a.native_prefix_ngl):
            p.error("Invalid --native-prefix-ngl for prefix/backend")
    elif a.banks == 0 or a.history_layout is not None or a.native_prefix_ngl is not None:
        p.error("Zero banks, history-layout and native-prefix-ngl are reserved for Native GPG")
    if a.runtime_ablation != "full" and not native:
        if a.mode != "pc" or a.banks != 2:
            p.error("runtime ablation requires PC mode and two banks")
        if a.runtime_ablation == "wo-multi-cycle":
            parts = a.layout.split(",")
            if not a.planner or sum(x.startswith("P") for x in parts) != 1 or not any(
                    x.startswith("G") and y.startswith("G") for x, y in zip(parts, parts[1:])):
                p.error("wo-multi-cycle requires --planner and explicit single-cycle GPU windows")
        elif a.planner or not a.history:
            p.error("scheduling ablations must replay exact Full Cycle chunks via --history")
    if a.planner and (a.history or a.mode == "plan" or (not native and a.banks != 2)):
        p.error("--planner requires a two-bank sweep without --history")
    if a.planner_ablation != "full" and (a.mode != "pc" or not a.planner or
                                         a.runtime_ablation != "full" or a.banks != 2):
        p.error("Planner ablation requires pc --planner with the full two-bank runtime")
    if a.profile_short_jsonl and not a.profile_jsonl:
        p.error("--profile-short-jsonl requires --profile-jsonl")
    if a.profile_jsonl and (a.mode != "pc" or not a.planner or a.runtime_ablation != "full" or a.banks != 2):
        p.error("recorded profiles require pc --planner with full two-bank runtime")
    if a.adaptive_chunks and (a.mode != "pc" or not a.planner or a.runtime_ablation != "full" or a.banks != 2):
        p.error("--adaptive-chunks requires pc --planner with the full two-bank runtime")
    if a.coalesce_tail and (not a.planner or a.mode != "pc"):
        p.error("--coalesce-tail requires pc --planner")
    if a.mmap and (a.mode != "pc" or a.resident == 1):
        p.error("--mmap requires PC mode without --resident 1")
    if a.resident is None:
        a.resident = 0 if a.mmap or native else 1
    a.history = a.history or DEFAULT_HISTORY
    if a.mode == "plan":
        Path(a.plan).write_text(json.dumps(load_history(a.history, a.layout), indent=2), encoding="utf-8")
        return
    if not a.model:
        p.error("--model required")
    if a.mode == "phone":
        env = dict(os.environ, LLAMA_DUAL_WINDOW=str(a.window), LLAMA_DUAL_TIMING="0")
        subprocess.run([a.exe, "cycle-phone-sweep", a.model, a.layout, "0.0.0.0", str(a.port), str(a.threads or 6),
                        str(a.sessions)], env=env, check=True)
    else:
        if a.planner:
            names = sorted(EXPECTED, key=lambda x: (x != "prompt_1024_10.txt", int(x.split("_")[1]), x))
            # Manifest widths are ignored when the native planner is enabled.
            rows = [dict(prompt=name, adaptive=True, layout=a.layout, xg=128, xp=128) for name in names]
        else:
            rows = load_history(a.history, a.history_layout if native else a.layout)
        run_pc(a, rows[:a.limit])


if __name__ == "__main__":
    main()
