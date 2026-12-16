"""Tests of scripts/verify/pr_mlx3.py. The rows here are constructed inputs for the arithmetic, not model
output, and no figure from this file is a result.

Provenance: written for this repository, 2026-12-16. Run: python3 -B -m unittest scripts/verify/test_pr_mlx3.py
"""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
_spec = importlib.util.spec_from_file_location("pr_mlx3", os.path.join(HERE, "pr_mlx3.py"))
g3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g3)
OLD = os.path.join(ROOT, "sandbox", "mlx-executor", "parity", "cases-mlx2.txt")
HELD = os.path.join(ROOT, "evidence", "m1", "mlx3", "held-out")


def calibration(value=0.01):
    return [(c, p, a, value) for c in g3.CASES for p in range(33) for a in g3.ARMS]


class Arithmetic(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.r = rng.normal(size=4096).astype(np.float32)
        self.e = rng.normal(scale=0.02, size=4096)

    def test_a_constant_moves_the_offset_and_not_the_shape(self):
        b0, s0 = g3.offset_and_shape((self.r + self.e).astype(np.float32), self.r)
        b1, s1 = g3.offset_and_shape((self.r + self.e + 0.25).astype(np.float32), self.r)
        self.assertAlmostEqual(b1 - b0, 0.25, places=6)
        self.assertAlmostEqual(s0, s1, places=6)

    def test_a_wrong_computation_is_still_a_shape_error(self):
        # a few wrong ids, a scale and a wrong row order each raise the shape error over twice the noise
        _, noise = g3.offset_and_shape((self.r + self.e).astype(np.float32), self.r)
        few = self.r + self.e
        few[:40] += 8.0
        for bad in (few, 1.1 * self.r + self.e, (self.r + self.e)[::-1]):
            _, shape = g3.offset_and_shape(bad.astype(np.float32), self.r)
            self.assertGreater(shape, g3.shape_bound(noise, noise))

    def test_a_logit_that_is_not_finite_is_refused(self):
        x = self.r.copy()
        x[3] = np.inf
        with self.assertRaises(g3.g2.Refused):
            g3.offset_and_shape(x, self.r)


class Bounds(unittest.TestCase):
    def test_the_rule(self):
        rows = [(c, p, a, -0.3 if (c, p, a) == ("one", 4, "O") else o) for c, p, a, o in calibration()]
        b_max, b_avg = g3.offset_bounds(rows)
        self.assertAlmostEqual(b_max, 0.6)
        self.assertAlmostEqual(b_avg, 2 * (0.01 * 296 + 0.3) / 297)

    def test_held_out_rows_do_not_move_the_bounds(self):
        rows = [(c, p, a, 9.0 if c in g3.HELD else o) for c, p, a, o in calibration()]
        self.assertEqual(g3.offset_bounds(rows), g3.offset_bounds(calibration()))

    def test_a_missing_position_is_refused(self):
        with self.assertRaises(g3.g2.Refused):
            g3.offset_bounds(calibration()[1:])


class Cases(unittest.TestCase):
    def test_the_case_file_is_the_nine_then_the_held_out(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "cases.txt")
            g3.write_cases(OLD, HELD, out)
            cases = g3.read_cases(out)
            old = g3.g2.read_cases(OLD)
            self.assertEqual({k: cases[k] for k in old}, old)
            self.assertEqual([len(cases[k]) for k in g3.HELD], [34, 256, 512, 1024])
            with open(out) as f, open(os.path.join(HELD, "..", "cases-mlx3.txt")) as committed:
                self.assertEqual(f.read(), committed.read())

    def test_a_changed_held_out_text_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for f in os.listdir(HELD):
                with open(os.path.join(HELD, f), "rb") as src, open(os.path.join(d, f), "wb") as dst:
                    dst.write(src.read())
            with open(os.path.join(d, "held-c.txt"), "ab") as f:
                f.write(b" ")
            with self.assertRaises(g3.g2.Refused):
                g3.write_cases(OLD, d, os.path.join(d, "out"))


if __name__ == "__main__":
    unittest.main()
