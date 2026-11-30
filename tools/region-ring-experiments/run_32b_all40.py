#!/usr/bin/env python3
"""Independent, resumable ShareGPT40 runner for the 32B Region Ring engine.

Passes are cached only for the same configuration, model/executable identity and
prompt contents. Every attempt has its own logs, telemetry and result.json.
Python 3.9+; Windows PowerShell users can call run_32b_all40.ps1.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

GROUPS = (128, 256, 512, 1024)
OPTIONAL_GROUPS = (0, 2048)
MAIN50_SHORT_GROUPS = (0, 128, 256, 512, 1024)
SELECTABLE_GROUPS = MAIN50_SHORT_GROUPS + (2048,)
FIXED_LAYOUT = "G8,P6,G8,P6,G8,P6,G8,P6,G8"  # 5*G8 + 4*P6 = 64 layers
CHUNK_TOKENS = 128
MODEL_LAYERS = 64
# Mistral Small 3.2 text decoder has 40 layers. This conservative
# G/C/P fixture is only for fixed tests; automatic search owns its layout.
MISTRAL_40_FIXED_LAYOUT = "G4,C5,P1,G4,C5,P1,G4,C5,P1,G4,C5,P1"


def default_layout_for_layers(n: int) -> str:
    if n == MODEL_LAYERS:
        return FIXED_LAYOUT
    if n == 40:
        return MISTRAL_40_FIXED_LAYOUT
    if 3 <= n <= 256:
        return f"G1,C{n - 2},P1"
    raise ValueError(f"unsupported model layer count: {n}")

SUPPORTED_CHUNKS = (8, 12, 16, 20, 24, 28, 32, 40, 48,
                    56, 64, 80, 96, 112, 128, 160, 192, 256)
FORCED_RING_ENV = {
    "LLAMA_HYBRID_REGION_RING_PLANNER": "apply-wide",
    "LLAMA_HYBRID_REGION_RING_SKIP_PROFILE": "1",
    "LLAMA_HYBRID_REGION_RING_CHUNK_TOKENS": str(CHUNK_TOKENS),
    "LLAMA_HYBRID_REGION_RING_FORCE_LAYOUT": FIXED_LAYOUT,
    "LLAMA_HYBRID_REGION_RING_FORCE_XC": str(CHUNK_TOKENS),
    "LLAMA_HYBRID_REGION_RING_FORCE_XG": str(CHUNK_TOKENS),
    "LLAMA_HYBRID_REGION_RING_FORCE_XP": str(CHUNK_TOKENS),
    "LLAMA_HYBRID_REGION_RING_DUPLEX_PROFILE": "0",
    "LLAMA_REGION_RING_COALESCE_TINY_TAIL": "1",
}
AUTO_RING_ENV = {
    # Native C++ profiles devices at model startup and searches APPLY_WIDE.
    # Forced layout / Chunk parameters must remain unset in auto mode.
    "LLAMA_HYBRID_REGION_RING_PLANNER": "apply-wide",
    "LLAMA_HYBRID_REGION_RING_SKIP_PROFILE": "0",
    "LLAMA_HYBRID_REGION_RING_CHUNK_TOKENS": str(CHUNK_TOKENS),
    "LLAMA_HYBRID_REGION_RING_DUPLEX_PROFILE": "0",
    "LLAMA_REGION_RING_COALESCE_TINY_TAIL": "1",
}
PROTECTED_RING_ENV = set(FORCED_RING_ENV) | {
    "LLAMA_REGION_RING_METRICS_FILE",
    "LLAMA_HYBRID_REGION_RING_PLAN_TOKENS",
    "LLAMA_HYBRID_REGION_RING_V1",
    "LLAMA_HYBRID_REGION_RING_EXEC",
    "LLAMA_HYBRID_REGION_RING_LAYOUT",
    "LLAMA_HYBRID_REGION_RING_PLAN_LAYOUT",
    "LLAMA_HYBRID_REGION_RING_LOCKED_LAYOUT",
    "LLAMA_REGION_RING_REAL_STAGE_PROFILE_CSV",
    "LLAMA_REGION_RING_GPU_BANK_FORCE_SMALL_BATCH",
    "LLAMA_REGION_RING_PRIORITY_BANK_MOVER",
    "LLAMA_REGION_RING_PHONE_EARLY_WEIGHT_RPC",
    "LLAMA_REGION_RING_PHONE_HTP_ONLY",
    "LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED",
    # Do not inherit old per-Stage logging from previous Profile5 invocations.
    "LLAMA_REGION_RING_TASK_TRACE",
    "LLAMA_REGION_RING_REAL_STAGE_PROFILE",
    "LLAMA_REGION_RING_PROFILE_KV_EXTEND",
    "LLAMA_REGION_RING_PC_MMAP_BUDGET",
    "LLAMA_REGION_RING_GPU_REGION_BUDGET_FRACTION",
    "LLAMA_REGION_RING_LOCKED_SKIP_MEMORY_CHECKS",
    "LLAMA_REGION_RING_LOCKED_MAX_XG",
    "LLAMA_REGION_RING_LOCKED_MAX_XP",
    "LLAMA_REGION_RING_PROFILE_SHORT_CHUNKS",
    "LLAMA_REGION_RING_LOCKED_SHORT_CHUNKS",
    # New Planner ablation must be explicitly selected per experiment.
    "LLAMA_REGION_RING_NO_DAG_PLANNER",
    "LLAMA_REGION_RING_MONOLITHIC_GPG",
    "LLAMA_REGION_RING_NATIVE_GPG_GPU_LAYERS",
    "LLAMA_REGION_RING_NATIVE_GPG_OP_OFFLOAD",
    "LLAMA_REGION_RING_NATIVE_GPG_REPLAY_MAIN50",
    # This is a resident-server-only opt-in. Never inherit it into the
    # ordinary one-process-per-Prompt CLI benchmark by accident.
    "LLAMA_REGION_RING_PER_REQUEST_CHUNKS",
}
UPPER_BOUNDS = {0: 128, 128: 255, 256: 511, 512: 1023, 1024: 2000, 2048: 4000}
SHORT_PROFILE_CHUNKS = (16, 24, 32, 64, 96, 128, 192, 256)
# Accept prior measured grids without recollecting Profile data. These
# historical X=8 points are never requested by the locked Chunk search.
LEGACY_SHORT_PROFILE_CHUNKS = (8,) + SHORT_PROFILE_CHUNKS
SHORT_LOCKED_PLAN_CHUNKS = (16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256)
LONG_HTP_KV_ANCHORS = (2048, 3072)
METRIC_RX = r"(\d+(?:\.\d+)?)"
RESULT_COLUMNS = (
    "prompt", "group", "prompt_tokens_hint", "context", "status", "attempt",
    "exit_code", "prefill_tokens", "prefill_ms", "prefill_tps",
    "decode_tokens", "decode_ms", "decode_tps", "wall_ms", "layout",
    "ring_complete", "plan_mode", "plan_applied", "plan_source",
    "plan_layout", "plan_baseline_layout", "plan_xc", "plan_xg",
    "plan_xp", "runtime_xc", "runtime_xg", "runtime_xp",
    "gpu_bank_streaming", "gpu_bank_force_small_batch",
    "gpu_bank_small_batch_override_applied", "gpu_bank_min_tokens",
    "bank_refills", "bank_h2d_ms", "bank_gpu_wait_ms",
    "bank_mover_wall_ms", "gpu_weight_stage_ms",
    "plan_predicted_ms", "plan_baseline_predicted_ms",
    "phone_native_profile_points", "early_weights_status",
    "early_weights_regions", "early_weights_wall_ms",
    "profile_epoch", "profile_stage_csv", "error", "result_file",
)


def normalize_layout(spec: str, model_layers: int = MODEL_LAYERS) -> str:
    """Validate and normalize G -> [C] -> [P] APPLY_WIDE topology.

    The native runtime accepts 1-8 complete cycles with an optional GPU tail.
    Explicit C0 stages are omitted from the canonical representation.
    """
    parts = [part.strip().upper() for part in spec.split(",")]
    parsed = []
    for part in parts:
        m = re.fullmatch(r"([GCP])(0|[1-9][0-9]*)", part)
        if not m:
            raise ValueError("Invalid -Layout segment: " + repr(part) +
                             ". Expected G8,P6,... with optional C layers.")
        kind, depth = m.group(1), int(m.group(2))
        if depth == 0 and kind != "C":
            raise ValueError("Only C0 may have zero layers")
        if depth:
            parsed.append((kind, depth))
    total = sum(depth for _, depth in parsed)
    if total != model_layers:
        raise ValueError(f"-Layout must allocate exactly {model_layers} layers; got {total}")
    i, cycles = 0, 0
    while i < len(parsed):
        if parsed[i][0] != "G":
            raise ValueError("-Layout must use G -> [C] -> [P] cycles, starting with G")
        i += 1
        if i == len(parsed):
            if cycles == 0:
                raise ValueError("-Layout cannot be GPU-only")
            break
        used = False
        if parsed[i][0] == "C":
            used = True
            i += 1
        if i < len(parsed) and parsed[i][0] == "P":
            used = True
            i += 1
        if not used:
            raise ValueError("-Layout needs C or P after G, except for final GPU tail")
        cycles += 1
        if cycles > 8:
            raise ValueError("-Layout supports a maximum of 8 cycles")
    return ",".join(f"{kind}{depth}" for kind, depth in parsed)


def default_out(args) -> Path:
    if args.auto_plan:
        return Path(f"{args.model_layers}layer-auto-plan-n1-all40")
    if (args.layout == FIXED_LAYOUT and args.chunk == CHUNK_TOKENS and
            args.xc == CHUNK_TOKENS and args.xg == CHUNK_TOKENS and
            args.xp == CHUNK_TOKENS and args.n_predict == 1 and
            not args.force_small_batch_mover and not args.boost_bank_mover and
            not args.no_mmap and args.inter_prompt_delay_seconds == 5 and
            not args.phone_weight_preload and not args.warmup):
        return Path("32b-g8p6-x128-n1-all40")  # normal-mode default
    slug = args.layout.lower().replace(",", "-")
    if len(slug) > 48:
        slug = slug[:37].rstrip("-") + "-" + hashlib.sha256(
            args.layout.encode("ascii")).hexdigest()[:8]
    suffix = ""
    if args.force_small_batch_mover:
        suffix += "-force-short-mover"
    if args.boost_bank_mover:
        suffix += "-boost-mover"
    if args.no_mmap:
        suffix += "-nommap"
    if args.inter_prompt_delay_seconds != 5:
        suffix += f"-pause{args.inter_prompt_delay_seconds:g}s"
    if args.phone_weight_preload:
        suffix += "-phone-weights"
    if args.warmup:
        suffix += "-warmup"
    return Path(f"32b-{slug}-base{args.chunk}-xc{args.xc}-xg{args.xg}"
                f"-xp{args.xp}-n{args.n_predict}{suffix}-all40")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def digest(path: Path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def file_id(path: Path):
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def read_manifest(folder: Path):
    path = folder / "manifest.csv"
    if not path.is_file():
        return {}
    result = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        for record in csv.DictReader(stream):
            normalized = {re.sub(r"[^a-z0-9]", "", (key or "").lower()): val
                          for key, val in record.items()}
            name = Path(normalized.get("file") or normalized.get("filename") or
                        normalized.get("promptfile") or "").name
            tokens = None
            # ShareGPT40 extractor emits actual_tokens_tokenizer. Its
            # normalized CSV header is "actualtokenstokenizer"; without it,
            # only-group 2048 silently falls back to the 4000-token bin bound.
            for field in ("modeltokens", "actualtokenstokenizer",
                          "tokenstokenizer", "tokenizerlength",
                          "tokenizerntokens", "tokenizerjstokens",
                          "prompttokens", "ntokens", "tokens"):
                val = normalized.get(field, "")
                if val and val.strip().isdigit() and int(val) > 0:
                    tokens = int(val)
                    break
            result[name] = tokens
    return result


def prompts_in(folder: Path, groups=GROUPS):
    expected = [(group, folder / f"prompt_{group}_{i:02}.txt")
                for group in groups for i in range(1, 11)]
    missing = [path.name for _, path in expected if not path.is_file()]
    if missing:
        raise ValueError(
            f"Prompt directory is missing files for groups {tuple(groups)}: " +
            ", ".join(missing))
    return expected


def parse_metrics(folder: Path, exit_code, wall_ms, auto_plan=False,
                  fixed_layout=FIXED_LAYOUT, xc=CHUNK_TOKENS,
                  xg=CHUNK_TOKENS, xp=CHUNK_TOKENS,
                  force_small_batch_mover=False, phone_weight_preload=False,
                  htp_only=False):
    perf = {}
    ring = []
    planner = {}
    phone_native_points = 0
    path = folder / "metrics.jsonl"
    if path.exists():
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                except (ValueError, TypeError):
                    continue
                kind = entry.get("type") if isinstance(entry, dict) else None
                if kind == "perf":
                    perf = entry
                elif kind == "planner" and entry.get("mode") == "apply-wide":
                    planner = entry
                elif kind == "phone_native_profile":
                    phone_native_points += 1
                elif kind == "measurement_start":
                    ring.clear()  # discard warmup telemetry
                elif kind == "region_ring":
                    ring.append(entry)

    def tail_text(path: Path, limit=4 * 1024 * 1024):
        if not path.is_file():
            return ""
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            return stream.read().decode("utf-8", errors="replace")

    logs = "\n".join(tail_text(folder / name)
                     for name in ("engine.stderr.log", "output.stdout.txt"))

    # Early HTP weights load happens in the PC model loader, before Prefill.
    # Read its events from the *full* stderr, not the final 4 MiB log tail:
    # verbose chunk timelines may be larger and hide model-load messages.
    early_started = early_done = early_joined = False
    early_failed = False
    early_regions = set()
    early_wall_ms = None
    # Auto Plan may choose a different number of NPU Regions every Prompt.
    # Compare preload acknowledgements with the actual selected layout,
    # never the forced 32B control layout used in fixed-mode experiments.
    preload_layout = (
        planner.get("selected_layout") or
        (ring[0].get("layout", "") if ring else "")
        if auto_plan else fixed_layout)
    expected_phone_regions = sum(
        stage.startswith("P") for stage in preload_layout.split(","))
    early_log = folder / "engine.stderr.log"
    if phone_weight_preload and early_log.is_file():
        with early_log.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "[REGION_RING_PHONE_EARLY_WEIGHTS]" not in line:
                    continue
                if "event=START" in line:
                    early_started = True
                if "event=FAIL" in line or ("event=JOIN" in line and "status=FAIL" in line):
                    early_failed = True
                if "event=REGION" in line and "status=PASS" in line:
                    match = re.search(r"\bregion=(\d+)", line)
                    if match:
                        early_regions.add(int(match.group(1)))
                if "event=DONE" in line and "status=PASS" in line:
                    early_done = True
                    match = re.search(r"\bwall_ms=([\d.]+)", line)
                    if match:
                        early_wall_ms = float(match.group(1))
                if "event=JOIN" in line and "status=PASS" in line:
                    early_joined = True
    early_valid = (early_started and early_done and early_joined and
                   len(early_regions) == expected_phone_regions and
                   not early_failed)
    early_status = ("PASS" if early_valid else
                    "FAIL" if early_failed else "UNVERIFIED") if phone_weight_preload else "OFF"

    def last(pattern):
        found = re.findall(pattern, logs, re.IGNORECASE)
        return found[-1] if found else None

    plan_error = last(
        r"\[REGION_RING_PLAN_APPLY\][^\n]*\breason=([A-Z0-9_]+)")
    # A forced layout is verified BEFORE llama.cpp emits the generic
    # HTP-only failure. Prefer the specific native FORCE rejection, not
    # NO_EXECUTABLE_HTP_ONLY_GPU_TAIL, which refers to auto search only.
    plan_force_reject = last(
        r"\[REGION_RING_PLAN_FORCE\][^\n]*\bstatus=REJECT[^\n]*")
    plan_force_reason = (
        re.search(r"\breason=([A-Z0-9_]+)", plan_force_reject).group(1)
        if plan_force_reject and re.search(
            r"\breason=([A-Z0-9_]+)", plan_force_reject) else None)
    plan_force_memory_diag = last(
        r"\[REGION_RING_PLAN_FORCE_MEMORY\][^\n]*")
    plan_force_bank_diag = last(
        r"\[REGION_RING_PLAN_FORCE_BANK\][^\n]*")
    plan_force_htp_diag = last(
        r"\[REGION_RING_PLAN_FORCE_HTP\][^\n]*")
    plan_memory_diag = last(
        r"\[REGION_RING_HTP_MEMORY_DIAG\][^\n]*")
    plan_profile_kv = last(
        r"\[REGION_RING_PROFILE_KV\][^\n]*")

    pre = last(r"prompt eval time\s*=\s*" + METRIC_RX + r"\s*ms\s*/\s*(\d+)\s*tokens")
    dec = last(r"(?<!prompt )eval time\s*=\s*" + METRIC_RX + r"\s*ms\s*/\s*(\d+)\s*runs")
    pre_ms = perf.get("prefill_ms", float(pre[0]) if pre else None)
    pre_tokens = perf.get("prefill_tokens", int(pre[1]) if pre else None)
    dec_ms = perf.get("decode_ms", float(dec[0]) if dec else None)
    dec_tokens = perf.get("decode_tokens", int(dec[1]) if dec else None)

    def tps(native, tokens, milliseconds):
        if native is not None:
            return native
        return round(tokens * 1000 / milliseconds, 3) if tokens and milliseconds else None

    ring_complete = bool(ring) and all(
        bool(item.get("complete")) and item.get("status") == 0 for item in ring
    )
    prefill_rings = [item for item in ring
                     if int(item.get("tokens") or 0) > 1]
    # In opt-in mode, an old executable may silently ignore the new env.
    # Never call such a run PASS without an explicit runtime acknowledgement.
    mover_unverified = force_small_batch_mover and (
        not prefill_rings or any(
            item.get("gpu_bank_force_small_batch") is not True
            for item in prefill_rings))
    mover_inactive = force_small_batch_mover and any(
        item.get("gpu_bank_streaming") is not True
        for item in prefill_rings)
    def stage_sum(field):
        return round(sum(float(row.get(field) or 0)
                         for row in prefill_rings), 3)
    if exit_code is None:
        status = "INTERRUPTED"
    elif exit_code == -9:
        status = "TIMEOUT"
    elif exit_code != 0:
        status = "FAIL"
    elif not perf and not ring:
        status = "NO_METRICS"
    elif not perf:
        status = "NO_PERF"
    elif not ring:
        status = "NO_RING"
    elif not pre_ms or not pre_tokens:
        status = "NO_PREFILL"
    elif not ring_complete:
        status = "INCOMPLETE_RING"
    elif phone_weight_preload and not early_valid:
        status = "PRELOAD_FAILED" if early_failed else "PRELOAD_UNVERIFIED"
    elif mover_unverified:
        status = "MOVER_UNVERIFIED"
    elif mover_inactive:
        status = "MOVER_INACTIVE"
    elif auto_plan and (not planner or not isinstance(planner.get("applied"), bool)):
        status = "NO_PLAN"
    elif auto_plan and htp_only and planner.get("applied") is not True:
        status = "NO_EXECUTABLE_PLAN"
    elif auto_plan and planner.get("applied") and (
            not planner.get("selected_layout") or
            any(item.get("layout") != planner["selected_layout"] for item in ring)):
        status = "PLAN_MISMATCH"
    elif not auto_plan and any(item.get("layout") != fixed_layout for item in ring):
        status = "WRONG_LAYOUT"
    else:
        # A baseline run can PASS after the planner explicitly decides to
        # keep it. plan_applied=False is visible in CSV and terminal output.
        status = "PASS"
    return {
        "status": status, "exit_code": exit_code, "wall_ms": round(wall_ms, 3),
        "prefill_tokens": pre_tokens, "prefill_ms": pre_ms,
        "prefill_tps": tps(perf.get("prefill_tps"), pre_tokens, pre_ms),
        "decode_tokens": dec_tokens, "decode_ms": dec_ms,
        "decode_tps": tps(perf.get("decode_tps"), dec_tokens, dec_ms),
        "ring_complete": ring_complete,
        "layout": ring[0].get("layout", "") if ring else "",
        "plan_mode": "native-auto" if auto_plan else "fixed",
        "plan_reject_reason": (
            plan_force_reason or plan_error) if auto_plan else None,
        "plan_force_reject": plan_force_reject if auto_plan else None,
        "plan_force_memory_diag": plan_force_memory_diag if auto_plan else None,
        "plan_force_bank_diag": plan_force_bank_diag if auto_plan else None,
        "plan_force_htp_diag": plan_force_htp_diag if auto_plan else None,
        "plan_memory_diag": plan_memory_diag if auto_plan else None,
        "plan_profile_kv": plan_profile_kv if auto_plan else None,
        "plan_applied": planner.get("applied") if auto_plan else status == "PASS",
        "plan_source": planner.get("source", "") if auto_plan else "forced-skip-profile",
        "plan_layout": planner.get("selected_layout", "") if auto_plan else fixed_layout,
        "plan_baseline_layout": planner.get("baseline_layout", "") if auto_plan else "",
        "plan_xc": planner.get("xc") if auto_plan else xc,
        "plan_xg": planner.get("xg") if auto_plan else xg,
        "plan_xp": planner.get("xp") if auto_plan else xp,
        "runtime_xc": ring[0].get("xc") if ring else None,
        "runtime_xg": ring[0].get("xg") if ring else None,
        "runtime_xp": ring[0].get("xp") if ring else None,
        "gpu_bank_streaming": any(
            row.get("gpu_bank_streaming") is True for row in prefill_rings),
        "gpu_bank_force_small_batch": any(
            row.get("gpu_bank_force_small_batch") is True for row in prefill_rings),
        "gpu_bank_small_batch_override_applied": any(
            row.get("gpu_bank_small_batch_override_applied") is True
            for row in prefill_rings),
        "gpu_bank_min_tokens": (
            prefill_rings[0].get("gpu_bank_min_tokens") if prefill_rings else None),
        "bank_refills": int(stage_sum("bank_refills")),
        "bank_h2d_ms": stage_sum("bank_h2d_ms"),
        "bank_gpu_wait_ms": stage_sum("bank_gpu_wait_ms"),
        "bank_mover_wall_ms": stage_sum("bank_mover_wall_ms"),
        "gpu_weight_stage_ms": stage_sum("gpu_weight_stage_ms"),
        "plan_predicted_ms": planner.get("predicted_ms") if auto_plan else None,
        "plan_baseline_predicted_ms": planner.get("baseline_predicted_ms") if auto_plan else None,
        "phone_native_profile_points": phone_native_points,
        "early_weights_status": early_status,
        "early_weights_regions": len(early_regions),
        "early_weights_wall_ms": early_wall_ms,
    }


def all_results(out: Path, prompts):
    output = {}
    for group, prompt in prompts:
        folder = out / "runs" / prompt.stem
        attempts = sorted(folder.glob("attempt-*/result.json"))
        if attempts:
            result_file = attempts[-1]
            try:
                result = json.loads(result_file.read_text(encoding="utf-8"))
                result["result_file"] = str(result_file)
                if result.get("status") == "RUNNING":
                    result["status"] = "INTERRUPTED"  # interrupted process or power loss
            except (ValueError, OSError):
                result = {"status": "INTERRUPTED", "result_file": str(result_file)}
        else:
            result = {"status": "PENDING", "attempt": 0}
        result.setdefault("prompt", prompt.name)
        result.setdefault("group", group)
        output[prompt.name] = result
    return output


def placement_lock_from_pass(row, model_layers, allow_failed_plan=False):
    """Freeze the FIRST applied Plan, optionally before runtime PASS.

    Plan placement is independent of runtime success. A failed first
    attempt may still have an authoritative selected_layout. Never use
    a missing or un-applied Planner result as a lock.
    """
    if row.get("plan_applied") is not True or (
            not allow_failed_plan and row.get("status") != "PASS"):
        raise ValueError("Cannot lock placement without an applied Plan")
    raw = row.get("plan_layout") or ""
    layout = normalize_layout(raw, model_layers)
    if row.get("status") == "PASS" and row.get("layout") != layout:
        raise ValueError("Planner-selected layout differs from executed Ring")
    return {
        "schema": 1, "layout": layout,
        "first_prompt": row["prompt"], "created_at": utc_now(),
        "first_xc": row.get("plan_xc"),
        "first_xg": row.get("plan_xg"),
        "first_xp": row.get("plan_xp"),
        "first_plan_status": row.get("status"),
        "source": "FIRST_APPLIED_PLAN" if allow_failed_plan else "FIRST_PASS",
        "max_gpu_region_budget_fraction": 0.5,
    }


def restore_placement_lock(out: Path, prompts, model_layers,
                           lock_on_first_plan=False):
    """Persist/restore an applied Plan; never silently unlock."""
    path = out / "placement-lock.json"
    if path.is_file():
        locked = json.loads(path.read_text(encoding="utf-8"))
        if locked.get("schema") != 1 or (
                normalize_layout(locked.get("layout", ""), model_layers) !=
                locked["layout"]):
            raise ValueError(f"Invalid placement-lock.json: {path}")
        return locked
    # Recover from a crash between saving result.json and writing the lock.
    # Scan the original dataset order and individual attempts, not just
    # summary.csv, since a later retry may have superseded a PASS.
    for _, prompt in prompts:
        folder = out / "runs" / prompt.stem
        for file in sorted(folder.glob("attempt-*/result.json")):
            try:
                row = json.loads(file.read_text(encoding="utf-8"))
                if (row.get("plan_applied") is True and
                        (row.get("status") == "PASS" or
                         (lock_on_first_plan and row.get("status") not in
                          ("RUNNING", "INTERRUPTED", "PENDING")))):
                    row["prompt"] = prompt.name
                    locked = placement_lock_from_pass(
                        row, model_layers,
                        allow_failed_plan=lock_on_first_plan)
                    save_json(path, locked)
                    return locked
            except (ValueError, OSError, KeyError):
                continue
    return None


def verify_placement_lock(row, locked):
    """A locked run must acknowledge the native chunk-only Planner path."""
    if row.get("status") != "PASS":
        return row
    if (row.get("plan_layout") != locked["layout"] or
            row.get("layout") != locked["layout"]):
        row["status"] = "PLAN_LOCK_MISMATCH"
        row["error"] = "Runtime/Planner changed frozen G/C/N layer layout"
    elif row.get("plan_source") != "locked_chunk_only":
        row["status"] = "PLAN_LOCK_UNVERIFIED"
        row["error"] = "Engine did not acknowledge native chunk-only search"
    return row


def write_summary(out: Path, prompts):
    latest = all_results(out, prompts)
    rows = [{column: latest[prompt.name].get(column, "") for column in RESULT_COLUMNS}
            for _, prompt in prompts]
    path = out / "summary.csv"
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    counts = {name: sum(v["status"] == name for v in latest.values())
              for name in ("PASS", "PENDING", "FAIL", "NO_METRICS", "NO_PERF",
                           "NO_RING", "NO_PREFILL", "INCOMPLETE_RING", "WRONG_LAYOUT",
                           "NO_PLAN", "NO_EXECUTABLE_PLAN",
                           "PLAN_MISMATCH", "TIMEOUT", "INTERRUPTED",
                           "MOVER_UNVERIFIED", "MOVER_INACTIVE",
                           "PRELOAD_FAILED", "PRELOAD_UNVERIFIED",
                           "PLAN_LOCK_MISMATCH", "PLAN_LOCK_UNVERIFIED")}
    save_json(out / "summary.json", {"updated_at": utc_now(), "total": len(prompts),
                                      "counts": counts, "summary_csv": str(path)})
    return counts


@contextlib.contextmanager
def single_runner(out: Path):
    lock_path = out / ".runner.lock"
    with lock_path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"x")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Output directory is already in use: {out}") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def choose_context(group, hint, args):
    estimate = hint if hint is not None else UPPER_BOUNDS[group]
    # A cap on Context is not an invitation to drop real prompt tokens.
    # The optional safety padding may shrink near the cap, but actual
    # tokenizer tokens plus requested output must always fit.
    required = estimate + args.n_predict
    if args.main50_short and required > args.max_context:
        raise ValueError(
            f"group {group}: {required} required tokens exceed "
            f"--max-context {args.max_context}")
    context = max(
        args.min_context,
        ((required + args.context_padding + 255) // 256) * 256)
    if args.main50_short:
        context = min(context, args.max_context)
    if context > args.max_context:
        raise ValueError(f"group {group}: context {context} exceeds --max-context {args.max_context}")
    return context, estimate


def build_process(args, prompt, ctx, estimate, metrics_path):
    env = os.environ.copy()
    # Mode-specific config owns the full Ring layout/profile policy. Clear
    # stale environment from previous G/C/N/A or fixed experiments.
    for key in PROTECTED_RING_ENV:
        env.pop(key, None)
    env.update({
        "LLAMA_HYBRID_REGION_RING_V1": "1",
        "LLAMA_HYBRID_REGION_RING_EXEC": "fifo-pc-phone",
        "LLAMA_HYBRID_REGION_RING_PLAN_TOKENS": str(estimate),
        "LLAMA_HYBRID_REGION_RING_GPU_WEIGHT_STREAM": "1" if args.streaming == "on" else "0",
        "LLAMA_REGION_RING_METRICS_FILE": str(metrics_path),
        **(AUTO_RING_ENV if args.auto_plan else {
            **FORCED_RING_ENV,
            "LLAMA_HYBRID_REGION_RING_CHUNK_TOKENS": str(args.chunk),
            "LLAMA_HYBRID_REGION_RING_FORCE_LAYOUT": args.layout,
            "LLAMA_HYBRID_REGION_RING_FORCE_XC": str(args.xc),
            "LLAMA_HYBRID_REGION_RING_FORCE_XG": str(args.xg),
            "LLAMA_HYBRID_REGION_RING_FORCE_XP": str(args.xp),
        }),
    })
    if args.auto_plan and getattr(args, "locked_layout", None):
        # User-fixed from first prompt or frozen after first PASS. Native
        # chunk-only search preserves the full memory/DAG guards.
        env["LLAMA_HYBRID_REGION_RING_LOCKED_LAYOUT"] = args.locked_layout
    if args.auto_plan and getattr(args, "force_plan_layout", None):
        # Native APPLY_WIDE forced A/B still checks exact DAG and
        # HTP Session/shared physical Android RAM budgets.
        env.update({
            "LLAMA_HYBRID_REGION_RING_FORCE_LAYOUT": args.force_plan_layout,
            "LLAMA_HYBRID_REGION_RING_FORCE_XC": str(args.force_plan_xc),
            "LLAMA_HYBRID_REGION_RING_FORCE_XG": str(args.force_plan_xg),
            "LLAMA_HYBRID_REGION_RING_FORCE_XP": str(args.force_plan_xp),
        })
    if args.auto_plan and args.htp_only:
        env["LLAMA_REGION_RING_PROFILE_GRID"] = args.profile_grid
    if args.pc_mmap_budget:
        # Native code also verifies the actual ml.use_mmap setting.
        env["LLAMA_REGION_RING_PC_MMAP_BUDGET"] = "1"
    if args.gpu_region_budget_fraction != 0.50:
        # GPU A+B peaks, KV, measured CUDA compute, and runtime reserves
        # are still checked against the physical 97%-of-free VRAM cap.
        env["LLAMA_REGION_RING_GPU_REGION_BUDGET_FRACTION"] = (
            f"{args.gpu_region_budget_fraction:.2f}")
    if args.skip_plan_memory_checks:
        # Native code verifies this is a locked HTP-only streamed plan.
        # Real GPU/PC/Phone allocation failures remain effective.
        env["LLAMA_REGION_RING_LOCKED_SKIP_MEMORY_CHECKS"] = "1"
    if args.max_plan_xg is not None:
        env["LLAMA_REGION_RING_LOCKED_MAX_XG"] = str(args.max_plan_xg)
    if args.max_plan_xp is not None:
        env["LLAMA_REGION_RING_LOCKED_MAX_XP"] = str(args.max_plan_xp)
    if args.main50_short or args.locked_short_chunks:
        # Sample 16/24+ on new runs; old Profiles containing an extra
        # X=8 point remain compatible. The locked search never chooses 8.
        env["LLAMA_REGION_RING_PROFILE_SHORT_CHUNKS"] = "1"
        env["LLAMA_REGION_RING_LOCKED_SHORT_CHUNKS"] = "1"
    if args.htp_only:
        # Preserve the proven 32B Phone-owned autonomous prefill contract.
        # -d CPU is a transport; all Phone Transformer layers run on HTP.
        # In particular, HTP_ONLY without GRAPHLESS would be rejected in
        # llama-context.cpp before the first Chunk.
        env.update({
            "LLAMA_HYBRID_REGION_RING_PHONE_RETURN_STREAM": "1",
            "LLAMA_REGION_RING_PHONE_AUTONOMOUS": "1",
            "LLAMA_REGION_RING_PHONE_AUTONOMOUS_FINAL": "1",
            "LLAMA_REGION_RING_PHONE_INPUT_PUSH": "1",
            "LLAMA_REGION_RING_PHONE_INPUT_STREAM": "1",
            "LLAMA_REGION_RING_PHONE_STATIC_TEMPLATES": "1",
            "LLAMA_REGION_RING_PHONE_GRAPHLESS": "1",
            "LLAMA_REGION_RING_PHONE_OWNED_PLAN_SHADOW": "1",
            "LLAMA_REGION_RING_PHONE_PLAN_ASYNC": "1",
            "LLAMA_REGION_RING_PRIORITY_BANK_MOVER": "1",
            "LLAMA_REGION_RING_PRIORITY_PHONE_PUSH": "1",
        })
    if args.htp_only and 2048 in (getattr(args, "only_group", None) or []):
        # An optional long-context group creates a NEW independent HTP grid
        # (256/512/1024/2048/3072) in a separate --out. No KV=4096 probe.
        env["LLAMA_REGION_RING_PROFILE_KV_EXTEND"] = "1"
    if args.real_stage_profile_csv is not None:
        env["LLAMA_REGION_RING_REAL_STAGE_PROFILE_CSV"] = str(args.real_stage_profile_csv)
    if getattr(args, "trace_tasks", False):
        # Protected from inherited environment, but set explicitly for an
        # isolated diagnostic run. Emitted after workers drain.
        env["LLAMA_REGION_RING_TASK_TRACE"] = "1"
    if args.profile_every:
        # Genuine per-Stage timestamps, not reconstructed from Prefill TPS.
        # The CPU/GPU rows feed rolling CSV; Phone only if authoritative
        # session-matched RPC logs are also supplied.
        env["LLAMA_REGION_RING_TASK_TRACE"] = "1"
        env["LLAMA_REGION_RING_REAL_STAGE_PROFILE"] = "1"
    if args.force_small_batch_mover:
        env["LLAMA_REGION_RING_GPU_BANK_FORCE_SMALL_BATCH"] = "1"
    if args.phone_weight_preload:
        # Keep the verified CPU-transport Phone model-owned preload path.
        env["LLAMA_REGION_RING_PHONE_HTP_ONLY"] = "1"
        env["LLAMA_REGION_RING_PHONE_EARLY_WEIGHT_RPC"] = args.rpc
        if args.htp_only:
            # Also needed by the unmeasured fixed-layout V0 calibration:
            # the Phone server starts with zero manually mapped Regions.
            env["LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED"] = "1"
    if args.boost_bank_mover:
        # Existing Windows C++ thread-local hook requests ABOVE_NORMAL.
        # Only the CPU Bank Mover thread is affected, not process priority.
        env["LLAMA_REGION_RING_PRIORITY_BANK_MOVER"] = "1"
    for entry in args.env:
        key, value = entry.split("=", 1)
        env[key] = value
    command = [str(args.exe), "-m", str(args.model), "--rpc", args.rpc,
               "--split-mode", "tensor", "--flash-attn", "on",
               "-c", str(ctx), "-b", str(args.batch), "-ub", str(args.ubatch),
               "-n", str(args.n_predict), "-t", str(args.threads),
               "--seed", str(args.seed), "--no-conversation",
               "-f", str(prompt), "-lv", str(args.log_verbosity)]
    if args.no_mmap:
        command.append("--no-mmap")
    if args.htp_only:
        # Graphless Phone skips the legacy 1-2 token warmup. An explicitly
        # opted-in diagnostic runs a representative prefill in THIS process,
        # then clears KV and resets timing before the measured prompt.
        diag_env = dict(entry.split("=", 1) for entry in args.env)
        full_prefill_warmup = (
            diag_env.get("LLAMA_REGION_RING_DIAG_FULL_WARMUP") == "1"
            and diag_env.get("LLAMA_HYBRID_PREFILL_WARMUP") == "1"
        )
        command.append("--warmup" if full_prefill_warmup else "--no-warmup")
    return command, env


def execute(args, prompt, group, context, estimate, out: Path, warmup=False):
    folder = out / "warmup" if warmup else out / "runs" / prompt.stem
    folder.mkdir(parents=True, exist_ok=True)
    attempt = max((int(p.name.split("-")[-1]) for p in folder.glob("attempt-[0-9]*")
                   if p.is_dir() and p.name.split("-")[-1].isdigit()), default=0) + 1
    trial = folder / f"attempt-{attempt:04}"
    trial.mkdir(exist_ok=False)
    command, env = build_process(args, prompt, context, estimate, trial / "metrics.jsonl")
    row = {"prompt": prompt.name, "group": group, "attempt": attempt,
           "context": context, "prompt_tokens_hint": estimate,
           "plan_mode": "native-auto" if args.auto_plan else "fixed",
           "status": "RUNNING", "warmup": bool(warmup),
           "profile_epoch": getattr(args, "profile_epoch", 0),
           "profile_stage_csv": str(args.real_stage_profile_csv or ""),
           "start_time": utc_now(), "command": command,
           "env_overrides": {key: val for key, val in env.items()
                             if key.startswith("LLAMA_HYBRID_REGION_RING_")
                             or key in ("LLAMA_REGION_RING_METRICS_FILE", "LLAMA_REGION_RING_COALESCE_TINY_TAIL",
                                        "LLAMA_REGION_RING_GPU_BANK_FORCE_SMALL_BATCH",
                                        "LLAMA_REGION_RING_PRIORITY_BANK_MOVER",
                                        "LLAMA_REGION_RING_PHONE_EARLY_WEIGHT_RPC",
                                        "LLAMA_REGION_RING_PHONE_HTP_ONLY")
                             or key in [e.split("=", 1)[0] for e in args.env]},
           "error": ""}
    result_file = trial / "result.json"
    save_json(result_file, row)
    start = time.monotonic()
    code = None
    try:
        with (trial / "output.stdout.txt").open("wb") as stdout, (trial / "engine.stderr.log").open("wb") as stderr:
            try:
                with subprocess.Popen(command, cwd=args.repo_root, env=env,
                                      stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr) as proc:
                    try:
                        proc.wait(timeout=args.timeout if args.timeout > 0 else None)
                        code = proc.returncode
                    except (KeyboardInterrupt, subprocess.TimeoutExpired):
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        if sys.exc_info()[0] is subprocess.TimeoutExpired:
                            code = -9
                        else:
                            raise
            except OSError as exc:
                row["error"] = f"LAUNCH_ERROR: {exc}"
                stderr.write((row["error"] + "\n").encode("utf-8"))
                code = 127
    finally:
        elapsed = (time.monotonic() - start) * 1000
        row.update(parse_metrics(trial, code, elapsed, auto_plan=args.auto_plan,
                                 fixed_layout=args.layout, xc=args.xc,
                                 xg=args.xg, xp=args.xp,
                                 force_small_batch_mover=args.force_small_batch_mover,
                                 phone_weight_preload=args.phone_weight_preload,
                                 htp_only=args.htp_only))
        row["end_time"] = utc_now()
        row["result_file"] = str(result_file)
        save_json(result_file, row)
    return row


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rpc", required=True)
    parser.add_argument("--prompt-dir", type=Path, default=Path(r"E:\llama\datasets\sharegpt\sharegpt40"))
    parser.add_argument("--out", type=Path, default=None,
                        help="default result directory depends on --auto-plan")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--model-layers", type=int, default=MODEL_LAYERS,
                        help="decoder layer count (default 64 for Qwen3-32B; 40 for Mistral Small 3.2)")
    parser.add_argument("--streaming", choices=("on", "off"), default="on")
    parser.add_argument("--auto-plan", action="store_true",
                        help="native hardware Profile plus APPLY_WIDE planning per process")
    parser.add_argument("--htp-only", action="store_true",
                        help="with --auto-plan use CPU RPC transport and 4 private HTP sessions; "
                             "Phone must set GGML_RPC_PHONE_NPU_PLAN_CONTROLLED=1")
    parser.add_argument("--lock-layout-after-first", action="store_true",
                        help="after first PASS freeze G/C/N layer layout; "
                             "later prompts tune only XC/XG/XP with memory guards")
    parser.add_argument("--sharegpt50-short-dataset", action="store_true",
                        help="shared fixed-mode ablation dataset: 50 prompts "
                             "across 0/128/256/512/1024, verified 64..128 "
                             "token group0 and max context 2048")
    parser.add_argument("--main50-short", action="store_true",
                        help="auto-plan: same ShareGPT50_short dataset plus "
                             "measured sub-32 Chunks and first-applied "
                             "1024_10 placement lock")
    parser.add_argument("--locked-layout", default=None,
                        help="user-fixed layer layout from FIRST prompt; "
                             "N is an alias for P; search XC/XG/XP per prompt "
                             "with native memory guards unless explicitly skipped")
    parser.add_argument("--locked-short-chunks", action="store_true",
                        help="opt in to 16/24/32+ Chunk search for short"
                             " prompts with --locked-layout and"
                             " --sharegpt50-short-dataset; reuses existing"
                             " measured short Profile (X=8 not sampled or selected)")
    parser.add_argument("--skip-plan-memory-checks", action="store_true",
                        help="diagnostic opt-in for --locked-layout: skip CPU, "
                             "GPU and HTP planned capacity feasibility, not "
                             "actual device allocations")
    parser.add_argument("--max-plan-xg", type=int, default=None,
                        help="upper bound on native GPU Chunk search for "
                             "--locked-layout, not a fixed XG (e.g. 128)")
    parser.add_argument("--max-plan-xp", type=int, default=None,
                        help="upper bound on native HTP Chunk search for "
                             "--locked-layout, not a fixed XP (e.g. 128)")
    parser.add_argument("--force-plan-layout", default=None,
                        help="optional HTP-only native forced G/[C]/P plan; "
                             "N is accepted as alias for P, with memory guards")
    parser.add_argument("--force-plan-xc", type=int, default=None,
                        help="forced CPU Chunk width (default 128)")
    parser.add_argument("--force-plan-xg", type=int, default=None,
                        help="forced PC GPU Chunk width (default 128)")
    parser.add_argument("--force-plan-xp", type=int, default=None,
                        help="forced Phone HTP Chunk width (default 128)")
    parser.add_argument("--force-small-batch-mover", action="store_true",
                        help="opt-in: enable GPU Bank Mover on short prefill, without changing decode")
    parser.add_argument("--no-phone-weight-preload", action="store_true",
                        help="disable model-load-time HTP preload (enabled for fixed Phone layouts)")
    parser.add_argument("--skip-warmup", action="store_true",
                        help="disable one unmeasured warm-up per invocation (enabled in fixed mode)")
    parser.add_argument("--warmup-prompt", default=None,
                        help="optional prompt file for unmeasured warm-up; default first scheduled prompt")
    parser.add_argument("--layout", default=None,
                        help="fixed G/[C]/P topology; default follows --model-layers")
    parser.add_argument("--chunk", type=int, default=None,
                        help="common XC/XG/XP Chunk width (default 128)")
    parser.add_argument("--xc", type=int, default=None,
                        help="override CPU/transfer Chunk width")
    parser.add_argument("--xg", type=int, default=None,
                        help="override PC GPU Chunk width")
    parser.add_argument("--xp", type=int, default=None,
                        help="override Phone Chunk width")
    parser.add_argument("--real-stage-profile-csv", type=Path, default=None,
                        help="optional measured Stage CSV for native Planner (needs --auto-plan)")
    parser.add_argument("--profile-every", type=int, default=0,
                        help="0 (default): calibrate independent G/C/N baseline once and reuse V0; "
                             "N>0: legacy rolling real Stage CSV refresh after every N PASS prompts")
    parser.add_argument("--trace-tasks", action="store_true",
                        help="diagnostic-only PC-clock Region/Chunk timeline; distinct run config")
    parser.add_argument("--profile-grid", choices=("quick", "full"),
                        default="quick", help="standalone G/C/N depth and Chunk grid")
    parser.add_argument("--update-profile", action="store_true",
                        help="force independent backend reprofiling before the first PASS Prompt")
    parser.add_argument("--phone-profile-log", type=Path, default=None,
                        help="optional Phone RPC trace file for verified HTP stage samples")
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--ubatch", type=int, default=2048)
    parser.add_argument("--n-predict", type=int, default=1, help="generated tokens per prompt (default 1 for prefill benchmark)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-verbosity", type=int, default=4)
    parser.add_argument("--no-mmap", action="store_true",
                        help="load GGUF without mmap (requires sufficient RAM)")
    parser.add_argument("--pc-mmap-budget", action="store_true",
                        help="opt-in PC mmap physical working-set budgeting:"
                             " full CPU weights plus GPU Bank A/B windows;"
                             " requires --auto-plan --htp-only and mmap")
    parser.add_argument("--gpu-region-budget-fraction", type=float, default=0.50,
                        help="opt-in max weight size per GPU Region as a fraction"
                             " of the actual GPU memory budget; 0.50 default,"
                             " up to 0.60; full two-Bank CUDA memory checks"
                             " remain mandatory")
    parser.add_argument("--min-context", type=int, default=256, help="minimum Context; auto-sized per prompt and 256-aligned")
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--context-padding", type=int, default=64, help="tokens reserved beyond prompt and generated token")
    parser.add_argument("--max-retries", type=int, default=1,
                        help="extra retries per failed prompt in the current invocation")
    parser.add_argument("--retry-delay", type=float, default=5,
                        help="seconds between attempts for the same failed prompt")
    parser.add_argument("--inter-prompt-delay-seconds", type=float, default=5,
                        help="seconds between executed prompts (default 5; 0 disables)")
    parser.add_argument("--boost-bank-mover", action="store_true",
                        help="raise Windows GPU Bank Mover CPU thread to ABOVE_NORMAL")
    parser.add_argument("--timeout", type=float, default=0, help="seconds; 0 disables")
    parser.add_argument("--only-group", type=int, choices=SELECTABLE_GROUPS, action="append")
    parser.add_argument("--only-prompt", action="append", default=[])
    parser.add_argument("--limit", type=int, default=0, help="max selected prompts this invocation; 0=all")
    parser.add_argument("--rerun-all", action="store_true", help="rerun PASS too; preserve old attempts")
    parser.add_argument("--retry-failed-only", action="store_true", help="skip PASS and never-run prompts")
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print commands without touching results")
    parser.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    args = parser.parse_args(argv)
    if not 3 <= args.model_layers <= 256:
        parser.error("--model-layers must be between 3 and 256")
    if args.htp_only and not args.auto_plan and args.layout is None:
        parser.error("--htp-only fixed mode requires explicit --layout; "
                     "use --auto-plan for independent profiling")
    if args.profile_every < 0:
        parser.error("--profile-every must be nonnegative")
    if args.main50_short:
        args.sharegpt50_short_dataset = True
        if args.locked_layout is not None:
            parser.error("--main50-short must auto-plan 1024_10; "
                         "do not pass --locked-layout")
        if args.real_stage_profile_csv is not None:
            parser.error("--main50-short requires a fresh measured short "
                         "Profile in the new --out directory")
        if not (args.auto_plan and args.htp_only and args.streaming == "on"):
            parser.error("--main50-short requires --auto-plan --htp-only --streaming on")
        if args.max_context != 2048:
            parser.error("--main50-short requires --max-context 2048")
        if args.force_plan_layout:
            parser.error("--main50-short must auto-plan its first placement, not FORCE it")
        args.lock_layout_after_first = True
        args.lock_on_first_plan = True
    if args.sharegpt50_short_dataset:
        if args.max_context != 2048:
            parser.error("--sharegpt50-short-dataset requires --max-context 2048")
        if args.only_group and 2048 in args.only_group:
            parser.error("ShareGPT50_short excludes group 2048")
    if args.lock_layout_after_first and not (args.auto_plan and args.htp_only):
        parser.error("--lock-layout-after-first requires --auto-plan --htp-only")
    if args.lock_layout_after_first and args.profile_every:
        parser.error("--lock-layout-after-first requires --profile-every 0")
    # User-fixed placement takes effect on the FIRST prompt, not after a
    # successful topology search. Native C++ still checks GPU/HTP/host RAM
    # and independently searches XC/XG/XP every time.
    if args.locked_layout is not None:
        if not (args.auto_plan and args.htp_only and args.streaming == "on"):
            parser.error("--locked-layout requires --auto-plan --htp-only "
                         "--streaming on")
        if args.profile_every:
            parser.error("--locked-layout requires --profile-every 0")
        try:
            args.locked_layout = normalize_layout(
                args.locked_layout.upper().replace("N", "P"),
                args.model_layers)
        except ValueError as exc:
            parser.error("--locked-layout: " + str(exc))
        if not any(part.startswith("P") for part in args.locked_layout.split(",")):
            parser.error("--locked-layout requires at least one N/P region")
        args.lock_layout_after_first = True
    args.user_fixed_layout = args.locked_layout
    if args.locked_short_chunks and (
            args.user_fixed_layout is None or
            not args.sharegpt50_short_dataset or args.main50_short):
        parser.error("--locked-short-chunks requires --locked-layout"
                     " and --sharegpt50-short-dataset, not --main50-short")
    if (args.max_plan_xg is not None or args.max_plan_xp is not None):
        if args.user_fixed_layout is None and not args.main50_short:
            parser.error("--max-plan-xg/--max-plan-xp require "
                         "--locked-layout or --main50-short ("
                         "caps apply only after the first placement Plan)")
        allowed_caps = {32, 48, 64, 80, 96, 112, 128, 160, 192, 256}
        if args.locked_short_chunks or args.main50_short:
            allowed_caps.update((16, 24))
        if any(v not in allowed_caps for v in
               (args.max_plan_xg, args.max_plan_xp) if v is not None):
            parser.error("--max-plan-xg/--max-plan-xp must be one of: "
                         "16,24 (short locked mode only),32,48,64,"
                         "80,96,112,128,160,192,256")
    if args.skip_plan_memory_checks and args.user_fixed_layout is None:
        parser.error("--skip-plan-memory-checks requires --locked-layout "
                     "(--auto-plan --htp-only --streaming on)")
    # An independent C/G/N calibration is generated at first model startup
    # and reused from --out/independent-profile on subsequent prompts.
    # Rolling runtime-Stage profiling is optional, never a prerequisite
    # for HTP-only auto-plan. In the one-shot experiment it MUST stay 0.
    if args.profile_every and not (args.auto_plan and args.htp_only):
        parser.error("--profile-every requires --auto-plan --htp-only")
    if args.phone_profile_log is not None and not args.profile_every:
        parser.error("--phone-profile-log requires --profile-every")
    if args.htp_only and args.n_predict != 1:
        parser.error("HTP-only autonomous prefill currently requires --n-predict 1")
    if args.pc_mmap_budget and (
            not args.auto_plan or not args.htp_only or
            args.streaming != "on" or args.no_mmap):
        parser.error("--pc-mmap-budget requires --auto-plan --htp-only "
                     "--streaming on; omit --no-mmap")
    if (not math.isfinite(args.gpu_region_budget_fraction) or
            not 0.50 <= args.gpu_region_budget_fraction <= 0.60):
        parser.error("--gpu-region-budget-fraction must be between 0.50 and 0.60")
    if args.gpu_region_budget_fraction != 0.50 and (
            not args.auto_plan or args.streaming != "on"):
        parser.error("--gpu-region-budget-fraction > 0.50 requires"
                     " --auto-plan --streaming on")
    if args.htp_only and args.no_phone_weight_preload:
        parser.error("--htp-only requires early Phone Region configuration")
    if args.auto_plan and args.warmup_prompt is not None:
        parser.error("--warmup-prompt requires fixed mode")
    if args.skip_warmup and args.warmup_prompt is not None:
        parser.error("--warmup-prompt cannot be combined with --skip-warmup")
    if args.force_small_batch_mover and (args.auto_plan or args.streaming != "on"):
        parser.error("--force-small-batch-mover requires fixed mode and --streaming on")
    if args.auto_plan and any(v is not None for v in
                              (args.layout, args.chunk, args.xc, args.xg, args.xp)):
        parser.error("--auto-plan cannot be combined with --layout, --chunk, --xc, "
                     "--xg or --xp. Use --force-plan-layout for HTP-only forcing.")
    any_force_plan = any(v is not None for v in (
        args.force_plan_layout, args.force_plan_xc,
        args.force_plan_xg, args.force_plan_xp))
    if any_force_plan:
        if args.user_fixed_layout is not None:
            parser.error("--locked-layout conflicts with --force-plan-*; "
                         "XC/XG/XP must remain automatically searched")
        if args.lock_layout_after_first:
            parser.error("--lock-layout-after-first cannot use --force-plan-*")
        if not (args.auto_plan and args.htp_only):
            parser.error("--force-plan-* requires --auto-plan --htp-only")
        if not args.force_plan_layout:
            parser.error("--force-plan-layout is required to force Chunk widths")
        try:
            # "N" is an alias for the same Phone physical backend ("P").
            args.force_plan_layout = normalize_layout(
                args.force_plan_layout.upper().replace("N", "P"),
                args.model_layers)
        except ValueError as exc:
            parser.error("--force-plan-layout: " + str(exc))
        for key in ("force_plan_xc", "force_plan_xg", "force_plan_xp"):
            if getattr(args, key) is None:
                setattr(args, key, CHUNK_TOKENS)
            width = getattr(args, key)
            if width not in SUPPORTED_CHUNKS:
                parser.error("--" + key.replace("_", "-") +
                             f"={width} unsupported; supported widths: " +
                             ", ".join(str(x) for x in SUPPORTED_CHUNKS))
    try:
        args.layout = normalize_layout(
            args.layout if args.layout is not None else
            default_layout_for_layers(args.model_layers), args.model_layers)
    except ValueError as exc:
        parser.error(str(exc))
    has_phone = any(part.startswith("P") for part in args.layout.split(","))
    args.phone_weight_preload = (has_phone and
                                 (not args.auto_plan or args.htp_only) and
                                 not args.no_phone_weight_preload)
    args.warmup = not args.auto_plan and not args.skip_warmup
    if args.phone_weight_preload and ("," in args.rpc or ":" not in args.rpc):
        parser.error("Phone model-load preload requires one --rpc host:port endpoint")
    if args.phone_weight_preload and args.log_verbosity < 4:
        parser.error("Phone model-load preload verification requires --log-verbosity >= 4")
    if args.force_small_batch_mover and sum(
            part.startswith("G") for part in args.layout.split(",")) < 2:
        parser.error("--force-small-batch-mover requires at least two GPU Regions")
    args.chunk = CHUNK_TOKENS if args.chunk is None else args.chunk
    args.xc = args.chunk if args.xc is None else args.xc
    args.xg = args.chunk if args.xg is None else args.xg
    args.xp = args.chunk if args.xp is None else args.xp
    for name in ("chunk", "xc", "xg", "xp"):
        width = getattr(args, name)
        if width not in SUPPORTED_CHUNKS:
            parser.error(f"--{name}={width} unsupported; supported widths: " +
                         ", ".join(str(x) for x in SUPPORTED_CHUNKS))
    if args.out is None:
        args.out = default_out(args)
    for key in ("exe", "model", "prompt_dir", "out", "repo_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.phone_profile_log is not None:
        args.phone_profile_log = args.phone_profile_log.expanduser().resolve()
        if not args.phone_profile_log.is_file():
            parser.error("--phone-profile-log does not exist: " +
                         str(args.phone_profile_log))
    if args.real_stage_profile_csv is not None:
        args.real_stage_profile_csv = args.real_stage_profile_csv.expanduser().resolve()
        if not args.auto_plan:
            parser.error("--real-stage-profile-csv requires --auto-plan")
        if not args.real_stage_profile_csv.is_file():
            parser.error("--real-stage-profile-csv does not exist: " +
                         str(args.real_stage_profile_csv))
    for label, path, kind in (("--exe", args.exe, "file"), ("--model", args.model, "file"),
                              ("--prompt-dir", args.prompt_dir, "dir"), ("--repo-root", args.repo_root, "dir")):
        if not (path.is_file() if kind == "file" else path.is_dir()):
            parser.error(f"{label} does not exist: {path}")
    if args.batch <= 0 or args.ubatch <= 0 or args.ubatch > args.batch:
        parser.error("require --batch >= --ubatch > 0")
    if args.n_predict <= 0 or args.min_context <= 0 or args.context_padding < 0 or args.max_context < args.min_context:
        parser.error("invalid prediction/context sizes")
    if (args.max_retries < 0 or args.retry_delay < 0 or args.timeout < 0 or
            args.limit < 0 or args.inter_prompt_delay_seconds < 0 or
            not math.isfinite(args.inter_prompt_delay_seconds)):
        parser.error("invalid retry/timeout/limit/inter-prompt delay")
    if not 0 <= args.log_verbosity <= 5:
        parser.error("--log-verbosity must be 0..5")
    if args.retry_failed_only and args.rerun_all:
        parser.error("--retry-failed-only conflicts with --rerun-all")
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*=.*", e, re.DOTALL) for e in args.env):
        parser.error("--env must use NAME=VALUE")
    # This opt-in is a planner-only ablation; block inheritance via
    # PROTECTED_RING_ENV but allow an explicit per-run CLI selection.
    no_dag_optin = "LLAMA_REGION_RING_NO_DAG_PLANNER"
    forbidden = sorted(
        {entry.split("=", 1)[0] for entry in args.env} &
        (PROTECTED_RING_ENV - {no_dag_optin}))
    if forbidden:
        parser.error("--env cannot override fixed Ring settings: " + ", ".join(forbidden))
    if any(entry.startswith(no_dag_optin + "=") and
           entry != no_dag_optin + "=1" for entry in args.env):
        parser.error("LLAMA_REGION_RING_NO_DAG_PLANNER only accepts 1")
    diag_env = dict(entry.split("=", 1) for entry in args.env)
    if (args.htp_only and
            diag_env.get("LLAMA_REGION_RING_DIAG_FULL_WARMUP") == "1" and
            diag_env.get("LLAMA_HYBRID_PREFILL_WARMUP") != "1"):
        parser.error("diagnostic Graphless warmup requires "
                     "--env LLAMA_HYBRID_PREFILL_WARMUP=1")
    if args.profile_every:
        required = {"LLAMA_REGION_RING_TASK_TRACE",
                    "LLAMA_REGION_RING_REAL_STAGE_PROFILE"}
        overrides = dict(entry.split("=", 1) for entry in args.env)
        if any(overrides.get(key, "1") != "1" for key in required):
            parser.error("--profile-every requires TASK_TRACE=1 and REAL_STAGE_PROFILE=1")
    return args


def require_htp_stage_rows(path: Path) -> int:
    """Do not confuse RPC-visible CPU profiling with Phone HTP samples."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            points = list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        raise ValueError(f"Cannot read calibrated Stage Profile {path}: {exc}") from exc
    try:
        phone = [p for p in points if p.get("device") == "PHONE"
                 and math.isfinite(float(p.get("compute_ms") or 0.0))
                 and float(p.get("compute_ms") or 0.0) > 0.0]
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid numeric Stage Profile values in {path}") from exc
    if not phone:
        raise ValueError(f"No REAL HTP Stage measurements in {path}; "
                         "never substitute RPC CPU Profile for HTP compute")
    return len(phone)


def htp_epoch_has_runtime_samples(meta: dict) -> bool:
    """Independent HTP points do not count as updated Phone service.

    V1 may contain 36 baseline NPU rows even when every Phone RPC timing
    pull returned zero records. In that case the mixed CPU/GPU-only update
    must not silently displace a working V0 HTP-only Plan.
    """
    diag = meta.get("diagnostic") or {}
    try:
        return int(diag.get("phone", 0)) > 0
    except (TypeError, ValueError):
        return False


def profile_once_resume_compatible(old: dict, new: dict) -> bool:
    """Permit a one-way Profile5 -> V0-only switch without redoing PASS prompts.

    Only rolling telemetry/epoch settings may differ. Model, executable,
    prompts, hardware, independent calibration and all other runtime settings
    must remain identical; this is NOT a general config compatibility bypass.
    """
    if (old.get("planning_mode") != "independent-backend-profile-then-plan" or
            old.get("phone_execution") != "CPU_TRANSPORT_HTP_ONLY_PLAN_CONTROLLED" or
            new.get("real_stage_profile_csv") != "AUTO_INDEPENDENT_G_C_N" or
            "rolling_profile_every" not in old or
            "rolling_profile_every" in new):
        return False
    compatible = dict(old)
    compatible.pop("rolling_profile_every")
    compatible.pop("rolling_phone_log", None)
    env = dict(compatible.get("effective_runtime_env") or {})
    next_env = new.get("effective_runtime_env") or {}
    for key in ("LLAMA_REGION_RING_TASK_TRACE",
                "LLAMA_REGION_RING_REAL_STAGE_PROFILE"):
        # Profile5 alone sets these flags to 1. A user-controlled difference
        # is retained so that it cannot be silently migrated.
        if key in env and key not in next_env and env[key] == "1":
            env.pop(key)
    compatible["effective_runtime_env"] = env
    return compatible == new


def require_long_htp_kv_anchors(path: Path, required=LONG_HTP_KV_ANCHORS):
    """Long-context plans require REAL 2048/3072 HTP measurements."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        available = {
            int(row.get("kv_tokens") or 0)
            for row in rows if row.get("device") == "PHONE"
            and math.isfinite(float(row.get("compute_ms") or 0.0))
            and float(row.get("compute_ms") or 0.0) > 0.0
        }
    except (OSError, csv.Error, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot validate long-KV HTP Profile {path}: {exc}") from exc
    missing = sorted(set(required) - available)
    if missing:
        raise ValueError(
            f"Long-context group needs measured HTP KV={list(required)}; "
            f"missing={missing} in {path}. Start with a NEW -Out directory "
            "and omit -RealStageProfileCsv to collect a fresh Profile. "
            "KV=4096 will not be probed."
        )


def verify_independent_profile(path: Path, required_kvs=(),
                               short_chunks=False, fixed_chunk=None,
                               adaptive_no_dag=False) -> int:
    """Fail closed on stale/truncated standalone calibration artifacts.

    A rolling epoch CSV is not a standalone Profile; validate the native
    profile.json only for the initial independent G/C/N baseline.
    """
    npu_points = require_htp_stage_rows(path)
    if required_kvs:
        require_long_htp_kv_anchors(path, required_kvs)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        points = list(csv.DictReader(stream))
    for backend in ("CPU", "GPU", "PHONE"):
        if not any(p.get("device") == backend and
                   math.isfinite(float(p.get("compute_ms") or 0.0)) and
                   float(p.get("compute_ms") or 0.0) > 0.0 for p in points):
            raise ValueError(f"Independent Profile missing measured {backend} "
                             f"backend points: {path}")
    json_path = path.with_suffix(".json")
    try:
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Independent profile.json missing or invalid: "
                         f"{json_path}") from exc
    if (metadata.get("schema") != 1 or
            metadata.get("mode") != "INDEPENDENT_BACKEND_PROFILE" or
            metadata.get("backends", {}).get("N") != "HTP_STRIPED" or
            len(metadata.get("stage_points", [])) != len(points)):
        raise ValueError(f"Independent profile.json does not match Stage CSV: "
                         f"{json_path}")
    if adaptive_no_dag:
        # The fixed Placement was scored at X64, but requests with only
        # 64..128 tokens need XG<=tokens/2. Verify that the old Profile
        # actually contains X32 for each backend rather than silently
        # relying on unavailable short-grid measurements.
        if fixed_chunk != 64 or 32 not in metadata.get("chunk_widths", ()):
            raise ValueError(
                "Adaptive no-DAG requests require measured X32/X64 "
                "grid anchors in old Profile: " + str(json_path))
        for backend in ("CPU", "GPU", "PHONE"):
            if not any(p.get("device") == backend and
                       int(p.get("tokens") or 0) == 32 and
                       math.isfinite(float(p.get("compute_ms") or 0.0)) and
                       float(p.get("compute_ms") or 0.0) > 0.0
                       for p in points):
                raise ValueError(
                    "Adaptive no-DAG requires measured " + backend +
                    " X32 Profile point: " + str(path))
    if fixed_chunk is not None:
        # The linear no-DAG selection uses only X=64. A legacy independent
        # Profile need not include the later adaptive 16/24/192/256 grid,
        # but all scored backend service points must actually exist.
        if fixed_chunk != 64 or fixed_chunk not in metadata.get(
                "chunk_widths", ()):
            raise ValueError(
                f"Fixed-64 no-DAG run requires X64 in independent Profile: "
                f"{json_path}")
        for backend in ("CPU", "GPU", "PHONE"):
            if not any(p.get("device") == backend and
                       int(p.get("tokens") or 0) == 64 and
                       math.isfinite(float(p.get("compute_ms") or 0.0)) and
                       float(p.get("compute_ms") or 0.0) > 0.0
                       for p in points):
                raise ValueError(
                    f"Fixed-64 no-DAG Profile lacks measured {backend}"
                    f" X64 compute point: {path}")
        if not any(p.get("device") == "PHONE" and
                   int(p.get("tokens") or 0) == 64 and
                   int(p.get("kv_tokens") or 0) == 2048 and
                   math.isfinite(float(p.get("compute_ms") or 0.0)) and
                   float(p.get("compute_ms") or 0.0) > 0.0
                   for p in points):
            raise ValueError(
                f"Fixed-64 no-DAG Profile lacks measured HTP"
                f" X64 KV=2048: {path}")
    if short_chunks:
        widths = tuple(metadata.get("chunk_widths", ()))
        if widths not in (SHORT_PROFILE_CHUNKS, LEGACY_SHORT_PROFILE_CHUNKS):
            raise ValueError("Short Chunk run requires measured 16/24 "
                             "independent Profile: " + str(json_path))
        for backend in ("CPU", "GPU", "PHONE"):
            if not any(p.get("device") == backend and
                       int(p.get("tokens") or 0) in (16, 24) and
                       float(p.get("compute_ms") or 0.0) > 0
                       for p in points):
                raise ValueError("Missing measured X=16/24 point for " +
                                 backend + " (X=8 is ignored): " + str(path))
        if not any(p.get("device") == "PHONE" and
                   int(p.get("kv_tokens") or 0) == 2048 and
                   float(p.get("compute_ms") or 0) > 0
                   for p in points):
            raise ValueError("Main50 ctx2048 requires a REAL Phone HTP "
                             "KV=2048 measurement: " + str(path))
    network = metadata.get("transfers", {})
    def valid_curve(direction):
        values = network.get(direction, [])
        return any(int(v.get("bytes", 0)) > 0 and
                   0 < float(v.get("ms", 0)) < math.inf for v in values)
    if not valid_curve("pc_to_phone") or not valid_curve("gpu_weight_h2d"):
        raise ValueError(f"Independent Profile missing PC->Phone or GPU H2D "
                         f"transfer curve: {json_path}")
    if not (valid_curve("phone_to_pc") or
            valid_curve("snapshot_phone_to_pc")):
        raise ValueError(f"Independent Profile missing Phone->PC "
                         f"return curve: {json_path}")
    return npu_points


def main(argv=None):
    args = get_args(argv)
    user_stage_csv = args.real_stage_profile_csv
    required_long_kv = LONG_HTP_KV_ANCHORS if (
        args.htp_only and 2048 in (args.only_group or [])) else ()
    if args.auto_plan and args.htp_only and user_stage_csv is None:
        # The first C++ startup profiles C/G/N independently before it
        # searches the Plan. No fixed Ring, V0 prefill or Prompt is run.
        args.real_stage_profile_csv = (
            args.out / "independent-profile" / "profile.csv")
        if not args.dry_run:
            args.real_stage_profile_csv.parent.mkdir(
                parents=True, exist_ok=True)
    prompt_groups = (MAIN50_SHORT_GROUPS if args.sharegpt50_short_dataset else
                     GROUPS + tuple(
                         group for group in (args.only_group or ())
                         if group not in GROUPS))
    prompts = prompts_in(args.prompt_dir, prompt_groups)
    manifest = read_manifest(args.prompt_dir)
    if args.sharegpt50_short_dataset:
        missing = [p.name for _, p in prompts if manifest.get(p.name) is None]
        if missing:
            raise ValueError("--main50-short needs tokenizer counts in manifest.csv: " +
                             ", ".join(missing[:15]))
        invalid_short = [p.name + "=" + str(manifest[p.name])
                         for group, p in prompts if group == 0 and
                         not 64 <= manifest[p.name] <= 128]
        if invalid_short:
            raise ValueError("0 group contains 64..128 actual tokens, not empty prompts: " +
                             ", ".join(invalid_short))
        if any((manifest[p.name] + args.n_predict) > 2048 for _, p in prompts):
            raise ValueError("A ShareGPT50_short prompt exceeds context 2048")
    decisions = {}
    for group, prompt in prompts:
        context, estimate = choose_context(group, manifest.get(prompt.name), args)
        # The first planned placement must be tuned at the *largest* context.
        # This decision is identical in anchor-only and full-resume runs.
        if args.main50_short and prompt.name == "prompt_1024_10.txt":
            context = 2048
        decisions[prompt.name] = {"context": context, "prompt_tokens_hint": estimate,
                                  "sha256": digest(prompt)}
    selections = [(g, p) for g, p in prompts
                  if (not args.only_group or g in args.only_group)
                  and (not args.only_prompt or p.name in args.only_prompt)]
    if args.only_prompt and set(args.only_prompt) - {p.name for _, p in prompts}:
        raise ValueError("Unknown --only-prompt file")
    if args.limit:
        selections = selections[:args.limit]
    # Make the effective planner token estimate visible before GPU/HTP
    # memory feasibility search; a bin-bound fallback should never be silent.
    for group, prompt in selections:
        hint = manifest.get(prompt.name)
        source = "MANIFEST" if hint is not None else "BIN_UPPER_BOUND"
        print(f"[PROMPT_TOKENS] prompt={prompt.name} group={group} "
              f"plan_tokens={decisions[prompt.name]['prompt_tokens_hint']} "
              f"source={source} context={decisions[prompt.name]['context']}",
              flush=True)
    if args.warmup_prompt is not None and args.warmup_prompt not in {
            p.name for _, p in prompts}:
        raise ValueError("Unknown --warmup-prompt file")
    if not selections:
        raise ValueError("No prompts selected")
    if args.main50_short and not (args.out / "placement-lock.json").is_file():
        first_anchor_only = (
            len(selections) == 1 and
            selections[0][1].name == "prompt_1024_10.txt")
        # A crash between result.json and placement-lock.json must not
        # force an expensive repeat of the long-context Plan. Recovery
        # still validates the chosen layout before restoring it.
        anchor_results = (args.out / "runs" / "prompt_1024_10").glob(
            "attempt-*/result.json")
        recoverable_anchor = False
        for saved in anchor_results:
            try:
                plan = json.loads(saved.read_text(encoding="utf-8"))
                if plan.get("plan_applied") is True and plan.get("plan_layout"):
                    recoverable_anchor = True
                    break
            except (OSError, ValueError):
                continue
        if not (first_anchor_only or recoverable_anchor):
            raise ValueError("--main50-short requires a first independent "
                             "--only-prompt prompt_1024_10.txt at ctx=2048 "
                             "to create placement-lock.json; then resume "
                             "the same --out without --only-prompt")
    config = {"version": 2, "model": file_id(args.model), "exe": file_id(args.exe),
              "rpc": args.rpc, "prompt_dir": str(args.prompt_dir),
              "prompts": decisions, "planner_search": "SKIPPED_FORCED_LAYOUT",
              "streaming": args.streaming, "fixed_layout": args.layout,
              "fixed_xc": args.xc, "fixed_xg": args.xg,
              "fixed_xp": args.xp, "tiny_tail_coalesce": True,
              "batch": args.batch, "ubatch": args.ubatch, "n_predict": args.n_predict,
              "threads": args.threads, "seed": args.seed, "log_verbosity": args.log_verbosity,
              "no_mmap": args.no_mmap, "min_context": args.min_context,
              "max_context": args.max_context, "context_padding": args.context_padding,
              "env": sorted(args.env),
              "inter_prompt_delay_seconds": args.inter_prompt_delay_seconds}
    # Preserve the original 64-layer run-config byte-for-byte for resume;
    # only a nondefault model depth creates a new configuration key.
    if args.model_layers != MODEL_LAYERS:
        config["model_layers"] = args.model_layers
    if getattr(args, "trace_tasks", False):
        config["diagnostic_task_trace"] = True
    if args.boost_bank_mover:
        config["bank_mover_priority"] = "ABOVE_NORMAL"
    if args.phone_weight_preload:
        config["phone_weight_preload"] = "PC_MODEL_LOAD_RPC_ALL_PHONE_REGIONS"
    if args.warmup:
        config["warmup"] = {"enabled": True, "prompt": args.warmup_prompt or "FIRST_SCHEDULED"}
    if args.force_small_batch_mover:
        # Do not change the legacy off-mode signature; ON requires a
        # different experiment output and a freshly rebuilt engine.
        config["force_small_batch_mover"] = True
    if args.htp_only and not args.auto_plan:
        config["phone_execution"] = "CPU_TRANSPORT_HTP_ONLY_FIXED_SKIP_PROFILE"
    if args.auto_plan:
        # Keep fixed-mode schema 2 intact for previously completed runs.
        # Automatic Profile + Plan has a separate output and signature.
        config.update({
            "version": 4, "planning_mode": "independent-backend-profile-then-plan",
            "independent_grid": args.profile_grid,
            **({"rolling_profile_every": args.profile_every,
                "rolling_phone_log": str(args.phone_profile_log or "")}
               if args.profile_every else {}),
            **({"phone_execution": "CPU_TRANSPORT_HTP_ONLY_PLAN_CONTROLLED"}
               if args.htp_only else {}),
            "planner_search": (
                "NATIVE_APPLY_WIDE_FORCE_HTP"
                if args.force_plan_layout else "NATIVE_APPLY_WIDE"),
            **({"forced_htp_plan": {
                "layout": args.force_plan_layout,
                "xc": args.force_plan_xc,
                "xg": args.force_plan_xg,
                "xp": args.force_plan_xp,
            }} if args.force_plan_layout else {}),
            "fixed_layout": None, "fixed_xc": None,
            "fixed_xg": None, "fixed_xp": None,
            "real_stage_profile_csv": (
                {**file_id(user_stage_csv),
                 "sha256": digest(user_stage_csv)}
                if user_stage_csv is not None else
                "AUTO_INDEPENDENT_G_C_N" if args.htp_only else None),
        })
    if args.pc_mmap_budget:
        config["pc_weight_accounting"] = "MMAP_CPU_FULL_GPU_TWO_BANK_WINDOWS"
    if args.gpu_region_budget_fraction != 0.50:
        config["gpu_region_max_budget_fraction"] = args.gpu_region_budget_fraction
    if args.lock_layout_after_first:
        config["lock_layout_after_first"] = True
        config["gpu_region_max_budget_fraction"] = args.gpu_region_budget_fraction
    if args.user_fixed_layout is not None:
        config["user_fixed_layer_layout"] = args.user_fixed_layout
    if args.sharegpt50_short_dataset:
        config["sharegpt50_short_dataset"] = True
    if args.locked_short_chunks:
        config["locked_short_chunks"] = True
        config["short_chunk_grid"] = list(SHORT_PROFILE_CHUNKS)
    if args.main50_short:
        config["main50_short"] = True
        config["short_chunk_grid"] = list(SHORT_PROFILE_CHUNKS)
    if args.main50_short or args.locked_short_chunks:
        config["short_locked_plan_chunk_grid"] = list(SHORT_LOCKED_PLAN_CHUNKS)
        config["placement_policy"] = "FIRST_APPLIED_LONG_PLAN_CHUNKS_ONLY"
        config["anchor_prompt"] = "prompt_1024_10.txt"
        config["anchor_context"] = 2048
    if args.skip_plan_memory_checks:
        config["plan_memory_policy"] = "SKIP_CAPACITY_ESTIMATES_LOCKED_ONLY"
    if args.max_plan_xg is not None:
        config["max_plan_xg"] = args.max_plan_xg
    if args.max_plan_xp is not None:
        config["max_plan_xp"] = args.max_plan_xp
    first_group, first_prompt = prompts[0]
    _, effective_env = build_process(args, first_prompt,
                                     decisions[first_prompt.name]["context"],
                                     decisions[first_prompt.name]["prompt_tokens_hint"],
                                     Path("telemetry-placeholder.jsonl"))
    config["effective_runtime_env"] = {
        key: value for key, value in sorted(effective_env.items())
        if key.startswith(("LLAMA_", "GGML_", "CUDA_"))
        and key != "LLAMA_REGION_RING_METRICS_FILE"
    }
    if args.auto_plan and args.htp_only and args.profile_every == 0:
        plan_policy = ("CHUNKS_ONLY_FROM_FIRST_PROMPT"
                       if args.user_fixed_layout is not None else
                       "CHUNKS_ONLY_AFTER_FIRST_PASS"
                       if args.lock_layout_after_first else "1")
        print("[PROFILE] policy=INDEPENDENT_ONCE active=V0 rolling=DISABLED "
              f"plan_per_prompt={plan_policy}", flush=True)
    if args.auto_plan:
        print(f"[PROFILE_PLAN] mode=NATIVE_APPLY_WIDE "
              f"native_profile=INDEPENDENT_BACKEND_GRID "
              f"fixed_layout={args.force_plan_layout or args.user_fixed_layout or 'OFF'} "
              f"baseline_chunk={CHUNK_TOKENS} "
              f"stage_csv={args.real_stage_profile_csv or 'NONE'} "
              "tail_coalesce=1", flush=True)
        if args.skip_plan_memory_checks:
            print("[PLAN_MEMORY] policy=SKIP_CAPACITY_ESTIMATES_LOCKED_ONLY"
                  " runtime_allocators=UNCHANGED", flush=True)
        if args.max_plan_xg is not None or args.max_plan_xp is not None:
            print(f"[PLAN_CHUNK_CAP] max_xg={args.max_plan_xg or 256} "
                  f"max_xp={args.max_plan_xp or 256} "
                  "search=AUTOMATIC_UNDER_CAP", flush=True)
        if args.sharegpt50_short_dataset:
            print("[MAIN50] groups=0,128,256,512,1024 total=50"
                  " group0_actual_tokens=64..128"
                  " max_context=2048"
                  f" planning={'FIRST_APPLIED_1024_10' if args.main50_short else 'FIXED_ABLATION'}",
                  flush=True)
        if args.lock_layout_after_first:
            print(
                "[PLAN_LOCK] policy=" +
                ("USER_FIXED_FROM_FIRST" if args.user_fixed_layout else
                 "FIRST_APPLIED_PLAN" if args.main50_short else
                 "FIRST_PASS_PLACEMENT") +
                f" later=CHUNK_ONLY gpu_region_max_budget_fraction={args.gpu_region_budget_fraction:.2f}"
                " persistent=placement-lock.json", flush=True)
        if args.force_plan_layout:
            print(f"[PLAN_FORCE] source=USER layout={args.force_plan_layout} "
                  f"XC={args.force_plan_xc} XG={args.force_plan_xg} "
                  f"XP={args.force_plan_xp} mode=HTP_ONLY_GUARDED "
                  "profile=V0", flush=True)
    else:
        print(f"[FIXED_RING] layout={args.layout} base_chunk={args.chunk} "
              f"XC={args.xc} XG={args.xg} XP={args.xp} profile=SKIPPED "
              f"tail_coalesce=1 force_short_mover={int(args.force_small_batch_mover)}", flush=True)
    print(f"[RUN_POLICY] between_prompts={args.inter_prompt_delay_seconds:g}s "
          f"retry_delay={args.retry_delay:g}s "
          f"bank_mover_priority={'ABOVE_NORMAL' if args.boost_bank_mover else 'DEFAULT'} "
          f"no_mmap={int(args.no_mmap)} "
          f"phone_preload={int(args.phone_weight_preload)} "
          f"warmup={int(args.warmup)}", flush=True)
    if args.dry_run:
        for group, prompt in selections:
            ctx = decisions[prompt.name]["context"]
            estimate = decisions[prompt.name]["prompt_tokens_hint"]
            command, _ = build_process(args, prompt, ctx, estimate, Path("metrics.jsonl"))
            print(f"[DRY_RUN] {prompt.name} group={group} tokens_hint={estimate} ctx={ctx}\n  " + subprocess.list2cmdline(command))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    with single_runner(args.out):
        config_file = args.out / "run-config.json"
        if config_file.is_file():
            old = json.loads(config_file.read_text(encoding="utf-8"))
            # Before this runner exposed a cooldown, consecutive prompts
            # ran immediately. Treat the absent field as 0 seconds for
            # comparison only, preserving old results and their file.
            old_compatible = dict(old)
            old_compatible.setdefault("inter_prompt_delay_seconds", 0)
            if old_compatible != config:
                if profile_once_resume_compatible(old_compatible, config):
                    # Archive the prior policy without touching successful
                    # result.json records or immutable epoch files.
                    backup = args.out / "run-config.profile5-before-once.json"
                    if not backup.exists():
                        save_json(backup, old)
                    save_json(config_file, config)
                    print("[PROFILE] event=POLICY_MIGRATION"
                          " from=ROLLING_PROFILE5 to=INDEPENDENT_ONCE"
                          " active=V0 existing_passes=PRESERVED"
                          f" prior_config={backup}", flush=True)
                else:
                    differences = [key for key in sorted(set(old_compatible) | set(config))
                                   if old_compatible.get(key) != config.get(key)]
                    raise ValueError("Existing results use a different configuration (" + ", ".join(differences[:10]) + "). Use another --out directory.")
        else:
            if any((args.out / "runs").glob("*/attempt-*/result.json")):
                raise ValueError("Existing runs without run-config.json. Use another --out directory.")
            save_json(config_file, config)
        write_summary(args.out, prompts)
        total = len(selections)
        latest = all_results(args.out, prompts)
        to_run = [(group, prompt) for group, prompt in selections
                  if not (latest[prompt.name]["status"] == "PASS"
                          and not args.rerun_all)
                  and not (args.retry_failed_only
                           and latest[prompt.name]["status"] == "PENDING")]

        if args.lock_layout_after_first:
            locked = restore_placement_lock(
                args.out, prompts, args.model_layers,
                lock_on_first_plan=args.main50_short)
            if locked is not None:
                if args.main50_short and locked.get("first_prompt") != "prompt_1024_10.txt":
                    raise ValueError("main50_short placement-lock.json must "
                                     "originate from prompt_1024_10.txt; "
                                     "start a new --out to avoid short-first layout")
                if (args.user_fixed_layout is not None and
                        locked["layout"] != args.user_fixed_layout):
                    raise ValueError("Existing placement-lock.json conflicts "
                                     "with --locked-layout; use another --out")
                args.locked_layout = locked["layout"]
                print(f"[PLAN_LOCK] event=RESTORE"
                      f" first_prompt={locked['first_prompt']}"
                      f" layout={args.locked_layout}"
                      " policy=CHUNKS_ONLY", flush=True)
            elif args.user_fixed_layout is not None:
                # Do not create a persistent lock until a genuine PASS.
                print(f"[PLAN_LOCK] event=USER_FIXED"
                      f" layout={args.locked_layout}"
                      " policy=CHUNKS_ONLY_FROM_FIRST"
                      " status=READY", flush=True)

        if args.auto_plan and args.htp_only and to_run:
            independent = args.out / "independent-profile" / "profile.csv"
            if args.update_profile:
                if sum(row["status"] == "PASS" for row in latest.values()) != 0:
                    raise ValueError("--update-profile after a successful Prompt "
                                     "requires a fresh --out directory so immutable "
                                     "Profile epochs and Plan results stay comparable")
                if user_stage_csv is not None:
                    raise ValueError("--update-profile conflicts with an explicit "
                                     "--real-stage-profile-csv")
                for stale in (independent,
                              independent.with_suffix(".json")):
                    stale.unlink(missing_ok=True)
                print("[PROFILE] event=FORCE_UPDATE"
                      " source=INDEPENDENT_BACKEND_GRID", flush=True)
            if user_stage_csv is None:
                if independent.is_file():
                    count = verify_independent_profile(
                        independent, required_long_kv,
                        short_chunks=(args.main50_short or args.locked_short_chunks))
                    print(f"[PROFILE] event=INDEPENDENT_REUSE"
                          f" npu_points={count} csv={independent}", flush=True)
                else:
                    print("[PROFILE] event=INDEPENDENT_START"
                          " grid=C_G_N_x_layers_x_chunks"
                          " fixed_ring=SKIPPED inference=SKIPPED"
                          " source=PC_NATIVE_AND_PHONE_RPC_HTP", flush=True)
            else:
                require_htp_stage_rows(user_stage_csv)
                if required_long_kv:
                    require_long_htp_kv_anchors(user_stage_csv, required_long_kv)

        # One unmeasured representative Prefill per invocation. It is
        # deliberately NOT an entry in runs/, summary.csv or PASS counts.
        # Rewarm on resume when work remains: the Phone RPC server may have
        # been restarted since the previous invocation.
        if args.warmup and to_run:
            if args.warmup_prompt is not None:
                warm_group, warm_prompt = next(
                    (group, prompt) for group, prompt in prompts
                    if prompt.name == args.warmup_prompt)
            else:
                warm_group, warm_prompt = to_run[0]
            warm_ctx = decisions[warm_prompt.name]["context"]
            warm_hint = decisions[warm_prompt.name]["prompt_tokens_hint"]
            print(f"[WARMUP] event=START prompt={warm_prompt.name}"
                  f" ctx={warm_ctx} preload={int(args.phone_weight_preload)}"
                  " counted=0", flush=True)
            try:
                warm_result = execute(args, warm_prompt, warm_group,
                                      warm_ctx, warm_hint, args.out, warmup=True)
            except KeyboardInterrupt:
                print("[WARMUP] event=INTERRUPTED counted=0", file=sys.stderr)
                return 130
            print(f"[WARMUP] event=DONE status={warm_result['status']}"
                  f" preload_status={warm_result.get('early_weights_status')}"
                  f" preload_regions={warm_result.get('early_weights_regions')}"
                  f" prefill_ms={warm_result.get('prefill_ms')}"
                  f" counted=0", flush=True)
            if warm_result["status"] != "PASS":
                print("[WARMUP] failed; no measured Prompt was started. "
                      f"See {args.out / 'warmup'} for stderr, metrics and result.json",
                      file=sys.stderr)
                return 1
            if args.inter_prompt_delay_seconds:
                print(f"[WARMUP_COOLDOWN] seconds={args.inter_prompt_delay_seconds:g}",
                      flush=True)
                time.sleep(args.inter_prompt_delay_seconds)
        elif args.warmup:
            print("[WARMUP] event=SKIP reason=NO_MEASURED_WORK", flush=True)

        previous_executed_prompt = None
        # First Plan consumes independent CPU/CUDA/HTP measurements; only
        # after 5 PASS results do runtime Stage samples refine this baseline.
        # The C++ E/Memory/Beam/DAG search still runs on EVERY Prompt.
        args.profile_epoch = 0
        initial_stage_csv = args.real_stage_profile_csv
        degraded_epochs: set[int] = set()
        for i, (group, prompt) in enumerate(selections, 1):
            previous = all_results(args.out, prompts)[prompt.name]
            if previous["status"] == "PASS" and not args.rerun_all:
                print(f"[{i}/{total}] SKIP PASS {prompt.name}", flush=True)
                continue
            if args.retry_failed_only and previous["status"] == "PENDING":
                print(f"[{i}/{total}] SKIP PENDING {prompt.name}", flush=True)
                continue
            if args.profile_every:
                from rolling_real_stage_profile import profile_snapshot
                passed = sum(
                    record["status"] == "PASS"
                    for record in all_results(args.out, prompts).values())
                epoch = passed // args.profile_every
                if epoch >= 1:
                    csv_file, meta, created = profile_snapshot(
                        args.out, epoch, args.profile_every,
                        args.phone_profile_log, initial_stage_csv)
                    require_htp_stage_rows(csv_file)
                    if args.auto_plan and args.htp_only and (
                            not htp_epoch_has_runtime_samples(meta) or
                            epoch in degraded_epochs):
                        if epoch not in degraded_epochs:
                            degraded_epochs.add(epoch)
                            print(
                                f"[PROFILE] event=FALLBACK"
                                f" rejected_version=V{epoch} active=V0"
                                f" reason=NO_MATCHED_PHONE_RUNTIME_SAMPLES"
                                f" cpu_points={meta['device_points']['CPU']}"
                                f" gpu_points={meta['device_points']['GPU']}"
                                f" npu_points={meta['device_points']['PHONE']}"
                                f" real_phone_samples="
                                f"{(meta.get('diagnostic') or {}).get('phone', 0)}"
                                f" immutable_csv={csv_file}", flush=True)
                        args.real_stage_profile_csv = initial_stage_csv
                        args.profile_epoch = 0
                    else:
                        args.real_stage_profile_csv = csv_file
                        if args.profile_epoch != epoch:
                            print(f"[PROFILE] event={'REFRESH' if created else 'REUSE'} "
                                  f"version=V{epoch} completed={passed}"
                                  f" cpu_points={meta['device_points']['CPU']}"
                                  f" gpu_points={meta['device_points']['GPU']}"
                                  f" npu_points={meta['device_points']['PHONE']}"
                                  f" real_phone_samples="
                                  f"{(meta.get('diagnostic') or {}).get('phone', 0)}"
                                  f" csv={csv_file}", flush=True)
                        args.profile_epoch = epoch
                else:
                    args.real_stage_profile_csv = initial_stage_csv
                    if args.profile_epoch != 0:
                        args.profile_epoch = 0
                    if passed == 0:
                        print("[PROFILE] event=BASELINE version=V0"
                              " source=INDEPENDENT_G_C_N"
                              " inference_before_plan=0", flush=True)
            # Pause once between actual prompts, never before the first run,
            # between retries, after the last run, or only to skip PASS entries.
            if previous_executed_prompt is not None and args.inter_prompt_delay_seconds:
                print(f"[INTER_PROMPT_PAUSE] after={previous_executed_prompt} "
                      f"before={prompt.name} seconds={args.inter_prompt_delay_seconds:g}",
                      flush=True)
                time.sleep(args.inter_prompt_delay_seconds)
            for retry in range(args.max_retries + 1):
                ctx = decisions[prompt.name]["context"]
                estimate = decisions[prompt.name]["prompt_tokens_hint"]
                print(f"[{i}/{total}] RUN {prompt.name} group={group} ctx={ctx} retry={retry}/{args.max_retries}", flush=True)
                try:
                    row = execute(args, prompt, group, ctx, estimate, args.out)
                except KeyboardInterrupt:
                    write_summary(args.out, prompts)
                    print("\nInterrupted; rerun the same command and --out to resume.", file=sys.stderr)
                    return 130
                counts = write_summary(args.out, prompts)
                if (args.auto_plan and args.htp_only and
                        user_stage_csv is None and
                        args.profile_epoch == 0):
                    independent = args.out / "independent-profile" / "profile.csv"
                    profile_error = None
                    try:
                        count = verify_independent_profile(
                        independent, required_long_kv,
                        short_chunks=(args.main50_short or args.locked_short_chunks))
                    except (OSError, ValueError, TypeError) as exc:
                        profile_error = str(exc)
                    if profile_error is None:
                        if retry == 0 and i == 1:
                            print(f"[PROFILE] event=INDEPENDENT_READY"
                                  f" npu_points={count}"
                                  f" json={independent.with_suffix('.json')}", flush=True)
                    elif row["status"] == "PASS":
                        row["status"] = "FAIL"
                        row["error"] = f"INDEPENDENT_PROFILE_INVALID: {profile_error}"
                        # execute() persists result.json itself. Rewrite it
                        # too; otherwise resume incorrectly counts this as
                        # PASS despite invalid standalone Profile data.
                        save_json(Path(row["result_file"]), row)
                        counts = write_summary(args.out, prompts)
                        print("[INDEPENDENT_PROFILE] status=FAIL"
                              f" reason={profile_error}", flush=True)
                if (args.lock_layout_after_first and
                        (row["status"] == "PASS" or
                         (args.main50_short and row.get("plan_applied") is True))):
                    if args.locked_layout is None:
                        frozen = placement_lock_from_pass(
                            row, args.model_layers,
                            allow_failed_plan=args.main50_short)
                        save_json(args.out / "placement-lock.json", frozen)
                        args.locked_layout = frozen["layout"]
                        print(f"[PLAN_LOCK] event=CREATE"
                              f" first_prompt={row['prompt']}"
                              f" first_status={row['status']}"
                              f" layout={args.locked_layout}"
                              " policy=CHUNKS_ONLY_NEXT_ATTEMPT", flush=True)
                    else:
                        if row["status"] == "PASS":
                            row = verify_placement_lock(
                                row, {"layout": args.locked_layout})
                        elif (args.main50_short and
                              row.get("plan_applied") is True and
                              row.get("plan_layout") != args.locked_layout):
                            row["status"] = "PLAN_LOCK_MISMATCH"
                            row["error"] = "Failed runtime Plan changed locked layer placement"
                        if row["status"] in ("PLAN_LOCK_MISMATCH", "PLAN_LOCK_UNVERIFIED"):
                            save_json(Path(row["result_file"]), row)
                            counts = write_summary(args.out, prompts)
                            print(f"[PLAN_LOCK] event=REJECT"
                                  f" prompt={prompt.name} reason={row['error']}",
                                  flush=True)
                        elif (args.user_fixed_layout is not None and
                              not (args.out / "placement-lock.json").is_file()):
                            # Persist ONLY after the actual executed layout
                            # and native Chunk-only Plan are both verified.
                            frozen = placement_lock_from_pass(row, args.model_layers)
                            frozen["source"] = "USER_FIXED_FROM_FIRST"
                            save_json(args.out / "placement-lock.json", frozen)
                            print(f"[PLAN_LOCK] event=CREATE"
                                  f" first_prompt={row['prompt']}"
                                  f" layout={frozen['layout']}"
                                  " policy=USER_FIXED_CHUNKS_ONLY", flush=True)
                print(f"  {row['status']}: prefill={row.get('prefill_tps')} tok/s "
                      f"({row.get('prefill_ms')} ms), decode={row.get('decode_tps')} tok/s "
                      f"attempt={row['attempt']}", flush=True)
                if args.force_small_batch_mover:
                    print(f"  [GPU_BANK_FORCE_SHORT] active={row.get('gpu_bank_streaming')} "
                          f"override_applied={row.get('gpu_bank_small_batch_override_applied')} "
                          f"refills={row.get('bank_refills')} "
                          f"mover_ms={row.get('bank_mover_wall_ms')} "
                          f"gpu_wait_ms={row.get('bank_gpu_wait_ms')}", flush=True)
                if args.auto_plan:
                    physical = str(row.get("plan_layout") or "").replace("P", "N") \
                        if args.htp_only else row.get("plan_layout")
                    print(f"  [PLAN] prompt={prompt.name} applied={row.get('plan_applied')} "
                          f"profile=V{row.get('profile_epoch', 0)} "
                          f"physical={physical} transport={'CPU' if args.htp_only else 'RPC'} "
                          f"source={row.get('plan_source')} "
                          f"chosen={row.get('plan_layout')} "
                          f"runtime={row.get('layout')} "
                          f"XC={row.get('plan_xc')} XG={row.get('plan_xg')} "
                          f"XP={row.get('plan_xp')} "
                          f"predicted_ms={row.get('plan_predicted_ms')}", flush=True)
                    if row["status"] != "PASS":
                        print(f"  [PLAN_DIAG] reason={row.get('plan_reject_reason')}"
                              f" {row.get('plan_memory_diag') or ''}", flush=True)
                        if row.get("plan_force_reject"):
                            print(f"  [PLAN_FORCE_DIAG] {row['plan_force_reject']}",
                                  flush=True)
                        if row.get("plan_force_memory_diag"):
                            print(f"  {row['plan_force_memory_diag']}",
                                  flush=True)
                        if row.get("plan_force_bank_diag"):
                            print(f"  {row['plan_force_bank_diag']}",
                                  flush=True)
                        if row.get("plan_force_htp_diag"):
                            print(f"  {row['plan_force_htp_diag']}",
                                  flush=True)
                        if row.get("plan_profile_kv"):
                            print(f"  {row['plan_profile_kv']}", flush=True)
                if row["status"] == "PASS":
                    break
                # A Stage profile is a performance prior, never a license
                # to discard a proven executable baseline. If an otherwise
                # complete epoch cannot produce any scoreable GPU-tail
                # candidate, retry with V0 and record its true provenance.
                if (args.auto_plan and args.htp_only and
                        args.profile_epoch > 0 and
                        retry < args.max_retries and
                        row.get("plan_reject_reason") in (
                            "NO_EXECUTABLE_HTP_ONLY_GPU_TAIL",
                            "NO_SCOREABLE_RUNTIME_PLAN")):
                    bad_epoch = args.profile_epoch
                    degraded_epochs.add(bad_epoch)
                    args.real_stage_profile_csv = initial_stage_csv
                    args.profile_epoch = 0
                    print(
                        f"[PROFILE] event=PLAN_RETRY_FALLBACK"
                        f" rejected_version=V{bad_epoch} active=V0"
                        f" reason={row['plan_reject_reason']}"
                        f" action=RETRY_INDEPENDENT_BASELINE", flush=True)
                if retry < args.max_retries and args.retry_delay:
                    time.sleep(args.retry_delay)
            previous_executed_prompt = prompt.name
            if row["status"] != "PASS" and args.stop_on_fail:
                break
        counts = write_summary(args.out, prompts)
        print(f"Summary: {args.out / 'summary.csv'} | "
              f"PASS={counts['PASS']} PENDING={counts['PENDING']} "
              f"FAILED={len(prompts)-counts['PASS']-counts['PENDING']}")
        return 0 if all(all_results(args.out, prompts)[p.name]["status"] == "PASS"
                        for _, p in selections) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[ALL40_INTERRUPTED] Rerun the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"[ALL40_ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)
