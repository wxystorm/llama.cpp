"""Resume regression using a fake llama-dual subprocess; no model needed."""
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_all50 as runner


class FakeSweep:
    def __init__(self, cmd, env, completed, rate, capture):
        manifest = Path(cmd[-1]).read_text(encoding="utf-8").splitlines()
        prompts = [Path(line.split("\t")[2]).read_text(encoding="utf-8") for line in manifest]
        replay = env.get("LLAMA_DUAL_PROFILE_REPLAY")
        ids = None
        if replay:
            data = Path(replay).read_text(encoding="ascii").splitlines()
            ids = list(map(int, data[-1].split()))
            assert len(ids) == len(prompts)
        capture.append((prompts, Path(replay).read_text(encoding="ascii") if replay else None))
        lines = [
            "CYCLE_RUNTIME_ABLATION mode=full",
            "CYCLE_PLAN role=cycle-pc-sweep layout=G2,P1,G2 banks=2 window=16",
            "CYCLE_WEIGHT_SOURCE mode=CPU_RESIDENT resident=1 mmap=0",
        ]
        if env["LLAMA_DUAL_PLANNER_ABLATION"] == "wo-dag":
            lines.append("CYCLE_PLANNER_ABLATION mode=wo-dag scoring=LINEAR_SUM_NO_QUEUE event_simulation=0")
        if env["LLAMA_DUAL_COALESCE_TAIL"] == "1":
            widths = [16, 24, 32, 64, 96, 128, 192, 256, 320]
        else:
            widths = [16, 24, 32, 64, 96, 128, 192, 256]
        for w in widths:
            for region in range(3):
                lines.append(f"CYCLE_SAMPLE region={region} width={w} chunks=4 compute_ms=1 link_ms={rate} refill_ms={0 if region == 1 else 2}")
        lines.append(f"CYCLE_CALIBRATION samples={len(widths)} elapsed_ms=100")
        completed = min(completed, len(prompts))
        for i in range(1, completed + 1):
            if ids is not None:
                lines.append(f"CYCLE_PROFILE_REPLAY index={i} profile={ids[i-1]}")
            if env["LLAMA_DUAL_COALESCE_TAIL"] == "1":
                lines.append(f"CYCLE_TAIL_COALESCE role=pc index={i} tokens=64")
            if env["LLAMA_DUAL_PLANNER"] == "1":
                xg, xp = 32, 32
                lines.append(f"CYCLE_SELECT index={i} tokens=64 xg={xg} xp={xp} planner_ms=1 predicted_ms=9 tried=10 requested_xg=32 requested_xp=32")
            else:
                xg, xp, _ = manifest[i-1].split("\t")
            lines.append(f"CYCLE_DONE pc tokens=64 xg={xg} xp={xp} planner_ms=1 predicted_ms=9 tried=10 "
                         "prefill_ms=10 tps=6400 preload_plus_prefill_ms=12 pc_cold_ms=15 bank_wait_ms=1 load_sum_ms=2 first_id=1")
        self.stdout = io.BytesIO(("\n".join(lines) + "\n").encode())
        self.rc = int(completed != len(prompts))

    def wait(self):
        return self.rc

    def poll(self):
        return self.rc

    def kill(self):
        pass


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.out = self.dir / "out"
        self.prompts = self.dir / "prompts"
        self.prompts.mkdir()
        names = sorted(runner.EXPECTED, key=lambda x: (x != "prompt_1024_10.txt", int(x.split("_")[1]), x))
        self.names = names
        for name in names:
            (self.prompts / name).write_text(name, encoding="utf-8")
        self.exe = self.dir / "llama-dual"
        self.model = self.dir / "model.gguf"
        self.exe.touch()
        self.model.touch()
        self.capture = []

    def run_attempt(self, completed, resume=False, limit=5, extra=(), rate=1, planner=True):
        argv = ["run_all50.py", "pc", "--layout", "G2,P1,G2", "--exe", str(self.exe),
                "--model", str(self.model), "--prompts", str(self.prompts), "--out", str(self.out),
                "--limit", str(limit)] + (["--planner"] if planner else []) + (["--resume"] if resume else []) + list(extra)
        with patch.object(sys, "argv", argv), patch.object(runner.subprocess, "Popen",
                side_effect=lambda cmd, env, **kw: FakeSweep(cmd, env, completed, rate, self.capture)):
            runner.main()

    def results(self):
        return [json.loads(line) for line in (self.out / "requests.jsonl").read_text().splitlines()]

    def test_multiple_interruptions_preserve_original_profile_and_results(self):
        with self.assertRaises(RuntimeError):
            self.run_attempt(2)
        original = self.results()
        self.assertEqual(len(original), 2)
        original_log = (self.out / "pc.log").read_bytes()
        # Torn last JSONL row and an invalid CSV tail must be repaired.
        with (self.out / "requests.jsonl").open("ab") as f:
            f.write(b'{"index":3')
        with (self.out / "requests.csv").open("a") as f:
            f.write("partial")
        with self.assertRaises(RuntimeError):
            self.run_attempt(1, resume=True, rate=9)
        self.run_attempt(2, resume=True, rate=12)
        self.assertEqual([x[0] for x in self.capture], [self.names[:5], self.names[2:5], self.names[3:5]])
        self.assertEqual(self.results()[:2], original)
        self.assertEqual([r["index"] for r in self.results()], list(range(1, 6)))
        self.assertEqual([r["prompt"] for r in self.results()], self.names[:5])
        self.assertEqual((self.out / "pc.log").read_bytes(), original_log)
        self.assertEqual(self.capture[1][1].splitlines()[2], self.capture[2][1].splitlines()[2])
        self.assertEqual(self.capture[2][1].splitlines()[2].split()[1], "1.0")
        self.assertTrue((self.out / "resume-001" / "pc.log").exists())
        with (self.out / "requests.csv").open(newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 5)
        with (self.out / "summary.csv").open(newline="") as f:
            summary = next(csv.DictReader(f))
        self.assertEqual(summary["count"], "5")
        self.assertAlmostEqual(float(summary["weighted_tps"]), 6400)
        self.run_attempt(0, resume=True)
        self.assertEqual(len(self.capture), 3)

    def test_legacy_resume_and_limit_extension(self):
        self.run_attempt(2, limit=2)
        (self.out / "run-config.json").unlink()
        (self.out / "resume-calibration.jsonl").unlink()
        self.run_attempt(3, resume=True, limit=5, rate=7)
        self.assertEqual(self.capture[1][0], self.names[2:5])
        self.assertEqual(len(self.results()), 5)
        self.assertEqual(self.capture[1][1].splitlines()[2].split()[1], "1.0")

    def test_reject_changed_settings_and_prompt(self):
        with self.assertRaises(RuntimeError):
            self.run_attempt(1)
        for extra in (["--coalesce-tail"], ["--window", "8"], ["--planner-ablation", "wo-dag"]):
            with self.assertRaises(ValueError):
                self.run_attempt(4, resume=True, extra=extra)
        (self.prompts / self.names[1]).write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_attempt(4, resume=True)
        self.assertEqual(len(self.capture), 1)
        self.assertEqual(len(self.results()), 1)

    def test_recorded_profile_resume(self):
        # First build two valid calibration files from a fake calibration.
        self.run_attempt(1, limit=1)
        long_profile = self.dir / "long.jsonl"
        short_profile = self.dir / "short.jsonl"
        long_profile.write_bytes((self.out / "profile.jsonl").read_bytes())
        short_profile.write_bytes(long_profile.read_bytes().replace(b'"link_ms": "1"', b'"link_ms": "2"'))
        self.out = self.dir / "recorded"
        args = ["--profile-jsonl", str(long_profile), "--profile-short-jsonl", str(short_profile)]
        with self.assertRaises(RuntimeError):
            self.run_attempt(2, extra=args)
        self.run_attempt(3, resume=True, extra=args)
        self.assertEqual([r["planning_profile_id"] for r in self.results()], [0, 1, 1, 1, 1])

    def test_historical_replay_resume(self):
        history = self.dir / "history.csv"
        with history.open("w", newline="") as f:
            fields = "prompt,status,runtime_layout,runtime_xg,runtime_xp,prompt_n,prefill_tps,prefill_ms".split(",")
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for name in self.names:
                writer.writerow(dict(prompt=name, status="PASS", runtime_layout="G2,P1,G2",
                                     runtime_xg=24, runtime_xp=48, prompt_n=64, prefill_tps=6400, prefill_ms=10))
        args = ["--history", str(history)]
        with self.assertRaises(RuntimeError):
            self.run_attempt(2, extra=args, planner=False)
        self.run_attempt(3, resume=True, extra=args, planner=False)
        self.assertEqual(self.capture[1][0], self.names[2:5])
        self.assertIsNone(self.capture[1][1])
        self.assertEqual([(r["xg"], r["xp"]) for r in self.results()], [(24, 48)] * 5)

    def test_no_completed_request_uses_new_live_calibration(self):
        with self.assertRaises(RuntimeError):
            self.run_attempt(0)
        with self.assertRaises(RuntimeError):
            self.run_attempt(1, resume=True, rate=3)
        self.assertIsNone(self.capture[1][1])
        self.run_attempt(4, resume=True, rate=4)
        self.assertEqual(self.capture[2][1].splitlines()[2].split()[1], "3.0")


if __name__ == "__main__":
    unittest.main()
