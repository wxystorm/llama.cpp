"""CPU-only checks of chunk fits and held-out interpolation."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench_gpu_chunks import analyze, main, WIDTHS


class ChunkFit(unittest.TestCase):
    def test_linear(self):
        rows, m = analyze(512, {x: [1+x/32, 1+x/32, 100] for x in WIDTHS})
        self.assertEqual(m["alpha_ms"], 1)
        self.assertEqual(m["beta_ms_per_token"], 1/32)
        self.assertEqual(m["r2"], 1)
        self.assertEqual(m["interp_max_abs_error_pct"], 0)
        self.assertGreater(m["common_held_out"], 0)
        self.assertEqual(m["common_adaptive_mape_pct"], 0)
        self.assertTrue(all(r["mad_ms"] == 0 for r in rows))

    def test_jump(self):
        rows, m = analyze(0, {x: [1+x/32+(x == 129)] for x in WIDTHS})
        self.assertEqual(m["worst_width"], 129)
        self.assertEqual(m["interp_worst_width"], 129)
        self.assertGreater(next(r["interp_error_pct"] for r in rows if r["width"] == 129), 0)

    def test_htp_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root/"llama-dual"
            model = root/"model.gguf"
            exe.touch()
            model.touch()
            raw = b"".join(f"CHUNK_SAMPLE 0 {w} {r} {w*100}\n".encode()
                           for w in (16, 32, 64) for r in range(3))
            with patch("bench_gpu_chunks.subprocess.Popen") as popen:
                proc = popen.return_value.__enter__.return_value
                proc.stdout = io.BytesIO(raw)
                proc.returncode = 0
                main(["--exe", str(exe), "--model", str(model), "--out", str(root/"out"),
                      "--backend", "htp", "--sessions", "3", "--htp-mapping", "rpc",
                      "--kv", "0", "--repeats", "3", "--widths", "16", "32", "64"])
                cmd = popen.call_args.args[0]
                self.assertEqual(cmd[1], "htp-chunk-bench")
                self.assertEqual(cmd[8:10], ["3", "0"])
                env = popen.call_args.kwargs["env"]
                self.assertEqual(env["GGML_HEXAGON_NDEV"], "3")
                self.assertEqual(env["LLAMA_DUAL_HTP_MAPPING"], "rpc")
            self.assertTrue((root/"out"/"fit.json").is_file())

    def test_constant_and_unbracketed(self):
        rows, m = analyze(0, {x: [5] for x in [120, 128, 131]})
        self.assertIsNone(m["r2"])
        self.assertEqual(m["held_out"], 0)
        self.assertTrue(all(r["interp_ms"] is None for r in rows))


if __name__ == "__main__":
    unittest.main()
