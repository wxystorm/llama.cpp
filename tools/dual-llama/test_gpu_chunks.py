"""CPU-only checks of chunk fits and held-out interpolation."""
import unittest

from bench_gpu_chunks import analyze, WIDTHS


class ChunkFit(unittest.TestCase):
    def test_linear(self):
        rows, m = analyze(512, {x: [1+x/32, 1+x/32, 100] for x in WIDTHS})
        self.assertEqual(m["alpha_ms"], 1)
        self.assertEqual(m["beta_ms_per_token"], 1/32)
        self.assertEqual(m["r2"], 1)
        self.assertEqual(m["interp_max_abs_error_pct"], 0)
        self.assertTrue(all(r["mad_ms"] == 0 for r in rows))

    def test_jump(self):
        rows, m = analyze(0, {x: [1+x/32+(x == 129)] for x in WIDTHS})
        self.assertEqual(m["worst_width"], 129)
        self.assertEqual(m["interp_worst_width"], 129)
        self.assertGreater(next(r["interp_error_pct"] for r in rows if r["width"] == 129), 0)

    def test_constant_and_unbracketed(self):
        rows, m = analyze(0, {x: [5] for x in [120, 128, 131]})
        self.assertIsNone(m["r2"])
        self.assertEqual(m["held_out"], 0)
        self.assertTrue(all(r["interp_ms"] is None for r in rows))


if __name__ == "__main__":
    unittest.main()
