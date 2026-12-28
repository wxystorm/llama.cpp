"""Regression tests for formal prompt selection and sample-cache resume."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_all50 as runner


class FakeRuntime(runner.Runtime):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def count(self, path):
        return int(path.read_text())

    def send(self, line):
        _, mode, _, cuts, path = line.split("\t")
        assert mode == "formal3"
        self.sent = (cuts, Path(path))
        if self.fail_at == self.sent[1].name:
            raise RuntimeError("simulated disconnect")
        self.executed.append(self.sent[1].name)

    def read_until(self, marker):
        assert marker == "JUPITER_DUAL_DONE "
        cuts, path = self.sent
        n = int(path.read_text())
        return dict(tokens=n, chunks=len(cuts.split(",")), cuts=cuts,
                    prefill_ms=1000, prefill_tps=n, head_ms=1, first_id=1), []


class PromptRangeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prompts = self.root / "prompts"
        self.prompts.mkdir()
        self.out = self.root / "out"
        self.names = [f"prompt_{g}_{i:02d}.txt" for g in runner.GROUPS for i in range(1, 11)]
        for name in self.names:
            group = int(name.split("_")[1])
            n = group + 71
            if name == "prompt_256_10.txt":
                n = 357
            (self.prompts / name).write_text(str(n))
        self.exe = self.root / "llama-dual"
        self.model = self.root / "model.gguf"
        self.exe.touch()
        self.model.touch()
        FakeRuntime.executed = []
        FakeRuntime.fail_at = None
        self.profile_calls = []
        self.plan_calls = []

    def profile(self, rt, a, paths, counts, root):
        self.profile_calls.append(([p.name for p in paths],
                                   min(paths, key=lambda p: (abs(counts[p]-357),p.name)).name))
        return []

    def plan(self, rt, a, path, n, b_rows, root):
        self.plan_calls.append(path.name)
        return runner.h.balanced_fill(n, 1, a.max_chunk)

    def run_main(self, *args):
        argv = ["run_all50.py", "--exe", str(self.exe), "--model", str(self.model),
                "--prompts", str(self.prompts), "--ip", "127.0.0.1", "--cpu", "64",
                "--gpu", "8", "--phone", "8", "--policy", "jupiter-dp", "--mmap",
                "--out", str(self.out), *args]
        with patch.object(sys, "argv", argv), patch.object(runner, "Runtime", FakeRuntime), \
             patch.object(runner, "stage2_profile", self.profile), \
             patch.object(runner, "exact_plan", self.plan), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            runner.main()

    def rows(self, file):
        with (self.out / file).open() as f:
            return list(csv.DictReader(f))

    def test_tail_resume(self):
        args = ("--start", "31", "--limit", "20")
        FakeRuntime.fail_at = self.names[35]
        with self.assertRaisesRegex(RuntimeError, "simulated disconnect"):
            self.run_main(*args)
        self.assertEqual(FakeRuntime.executed, self.names[30:35])
        self.assertEqual([r["prompt"] for r in self.rows("requests.csv")], self.names[30:35])
        FakeRuntime.fail_at = None
        self.run_main(*args, "--resume")
        self.assertEqual(FakeRuntime.executed, self.names[30:])
        self.assertEqual([r["prompt"] for r in self.rows("requests.csv")], self.names[30:])
        self.assertEqual({r["group"]: int(r["count"]) for r in self.rows("summary.csv")},
                         {"all": 20, "512": 10, "1024": 10})
        self.assertEqual(self.profile_calls,
                         [(self.names, "prompt_256_10.txt")] * 2)
        self.assertTrue(all(n in self.names[30:] for n in self.plan_calls))
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual((manifest["formal_start"], manifest["formal_count"]), (31, 20))
        self.assertEqual(len(manifest["prompts"]), 50)
        for changed in (("--start", "32", "--limit", "19"), ("--start", "31", "--limit", "10")):
            with self.assertRaises(SystemExit):
                self.run_main(*changed, "--resume")
        self.assertEqual(FakeRuntime.executed, self.names[30:])

    def test_default_full_and_limit(self):
        self.run_main()
        self.assertEqual(FakeRuntime.executed, self.names)
        self.assertEqual(self.profile_calls, [(self.names, "prompt_256_10.txt")])
        self.out = self.root / "limited"
        FakeRuntime.executed = []
        self.run_main("--limit", "3")
        self.assertEqual(FakeRuntime.executed, self.names[:3])

    def test_invalid_start_and_missing_prompt(self):
        for start in ("0", "51"):
            with self.assertRaises(SystemExit):
                self.run_main("--start", start, "--limit", "20")
        (self.prompts / self.names[0]).unlink()
        with self.assertRaises(SystemExit):
            self.run_main("--start", "31", "--limit", "20")
        self.assertFalse(FakeRuntime.executed)


if __name__ == "__main__":
    unittest.main()
