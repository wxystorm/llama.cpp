"""Hardware-free regression tests for the 70B resident entry point."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import jupiter70b_50 as launch
import phone_owned_models as models
import run_phone_owned_full_suite as suite
from jupiter_memory_partition import GGUFWeights
from jupiter_planner import QProfile, solve_sequence
from resident_runtime import ResidentServer
from run_sequence_pipeline import first_chunk_candidates, resolve_stage2


class Test70B(unittest.TestCase):
    def test_two_policies_and_50_prompt_preflight(self):
        weights = GGUFWeights(architecture="llama", layers=(1024,) * 80,
                              other_bytes=1024, file_bytes=81 * 1024,
                              embedding_length=8192, attention_head_count=64,
                              attention_head_count_kv=8, rope_dimension_count=128)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                models, "read_gguf_weights", return_value=weights):
            root = Path(tmp)
            for name in ("model.gguf", "llama-server.exe", "llama-cli.exe", "llama-tokenize.exe"):
                (root / name).touch()
            for group in (0, 128, 256, 512, 1024):
                for i in range(1, 11):
                    (root / f"prompt_{group}_{i:02}.txt").write_text(f"{group} {i}")
            model = root / "model.gguf"
            self.assertEqual(models.resolve_splits(models.inspect_model(model)), ([72], 64))
            base = ["--model", str(model), "--prompts", tmp, "--bin", tmp,
                    "--rpc", "localhost:10139", "--dry-run"]
            for policy, extra in [("jupiter-dp", []),
                                  ("jupiter-offline-dp", ["--sequence-policy", "jupiter-offline-dp"])]:
                out = root / policy
                cmd = launch.suite_command(base + extra + ["--out", str(out)])
                with patch.object(sys, "argv", cmd[1:]), patch.object(
                        suite, "count_model_tokens", return_value=259):
                    self.assertEqual(suite.run(), 0)
                cfg = json.loads((out / "suite-manifest.json").read_text())["config"]
                self.assertEqual((cfg["model_layers"], cfg["cpu_layers"], cfg["layouts"]), (80, 64, [72]))
                self.assertEqual(cfg["sequence_policy"], policy)
                self.assertEqual(cfg["prompt_mode"], "CHAT")
                self.assertEqual(len(cfg["prompts"]), 50)
                self.assertTrue(all(not item["chunks"] for item in cfg["prompts"]))

    def test_worker_modes(self):
        args = argparse.Namespace(model_size="70b", model="model.gguf", rpc="localhost:10139",
                                  cpu_layers=64, sessions=4, resident_server="server",
                                  timeout_seconds=3600)
        for policy in ("jupiter-dp", "jupiter-offline-dp"):
            args.sequence_policy = policy
            for calibration in (True, False):
                worker = ResidentServer(args, 72, True, Path("."), 256, calibration=calibration)
                self.assertTrue(worker.config["mmap"])
                raw = calibration and policy == "jupiter-offline-dp"
                self.assertEqual(worker.config["prompt_mode"], "RAW" if raw else "CHAT")

    def test_259_uses_feasible_measured_b(self):
        curve = dict(pc_layers=72, max_chunk=256, threshold=.90, candidates=[
            dict(chunk_tokens=x, pc_compute_ms=x/rate, phone_compute_ms=x/rate, samples=2)
            for x, rate in [(64, 4), (128, 8), (256, 10)]])
        _, n, b, limit, _ = resolve_stage2(curve, target_tokens=259)
        self.assertEqual(b, 128)
        self.assertNotIn(256, first_chunk_candidates(n, b, limit))
        profile = QProfile([dict(x=x, y=y, device=d, latency_ms=1+x*.5+y*.001)
                            for d in ("CPU", "CUDA0", "PHONE_NATIVE")
                            for x in (128, 131, 256) for y in (0, 128, 131)])
        cuts = solve_sequence(profile, n, 3, b, limit, 16).chunks
        self.assertEqual(sum(cuts), 259)
        self.assertTrue(all(b <= x <= limit for x in cuts))
