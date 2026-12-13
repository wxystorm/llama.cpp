"""Run the native Jupiter ShareGPT50 suite for Llama 3.3 70B.

The default policy calibrates b, measures q and refines each sequence plan.
Use jupiter-offline-dp for the shared two-device table. Each policy owns a
separate directory. The previous fixed-256 CSV cannot seed a DP run.
"""
import argparse
from pathlib import Path
import subprocess
import sys


def suite_command(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rpc", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--bin", type=Path, default=Path("build-jupiter/bin/Release"))
    p.add_argument("--out", type=Path)
    p.add_argument("--sequence-policy", choices=("jupiter-dp", "jupiter-offline-dp"),
                   default="jupiter-dp")
    p.add_argument("--max-chunk", type=int, choices=(128, 256), default=256)
    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.sequence_policy == "jupiter-offline-dp":
        if args.max_chunk != 256:
            p.error("the offline table covers 2048 tokens in at most eight chunks")
    elif args.profile_only:
        p.error("--profile-only requires --sequence-policy jupiter-offline-dp")
    out = args.out or Path(f"jupiter-70b-c64-g8-n8-{args.sequence_policy}-max{args.max_chunk}-50")
    if (out / "results.csv").exists() and (out / "manifest.json").exists():
        p.error("choose a new output directory for DP instead of the fixed-256 run")
    command = [
        sys.executable, str(Path(__file__).with_name("run_phone_owned_full_suite.py")),
        "--exe", str(args.bin / "llama-cli.exe"),
        "--tokenizer", str(args.bin / "llama-tokenize.exe"),
        "--resident-server", str(args.bin / "llama-server.exe"),
        "--model", str(args.model), "--model-size", "70b", "--rpc", args.rpc,
        "--prompts-dir", str(args.prompts), "--out-dir", str(out),
        "--cpu-layers", "64", "--layouts", "72", "--sessions", "4",
        "--expected-count", "50", "--run-mode", "autonomous",
        "--sequence-policy", args.sequence_policy, "--max-chunk", str(args.max_chunk),
        "--timeout-seconds", "3600", "--resume",
    ]
    if args.profile_only:
        command.append("--profile-only")
    if args.dry_run:
        command.append("--dry-run")
    return command


if __name__ == "__main__":
    sys.exit(subprocess.call(suite_command()))
