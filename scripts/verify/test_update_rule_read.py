#!/usr/bin/env python3
# Provenance: written in this repository by the night review of 2026-12-23 (PR 185). Tests of
# update_rule_read.py at each threshold of PR-REG-LEARN-1's reading and on either side of it.
# Usage: python3 -I -B scripts/verify/test_update_rule_read.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import update_rule_read as r  # noqa: E402

BASE = {"H vs W ": "-0.50% [-0.90%, -0.10%]", "H0 vs W": "-0.20% [-0.60%, +0.20%]",
        "H vs H0": "-0.30% [-0.50%, -0.05%]", "H vs C ": "-1.00% [-2.00%, -0.01%]",
        "H vs B ": "+0.10% [-0.20%, +0.40%]"}


def cell(name="CODE", reply=32, replay=("true", "true", "true"), **over):
    vals = dict(BASE)
    for k, v in over.items():
        vals[{"hw": "H vs W ", "h0w": "H0 vs W", "hh0": "H vs H0", "hc": "H vs C ", "hb": "H vs B "}[k]] = v
    lines = ["%s reply=%d fit=10 test=20 test_tokens=640" % (name, reply), "  W   steps/token 1.0000"]
    lines += ["  %s %s" % (k, v) for k, v in vals.items()]
    lines.append("  fixed lengths (not arms): L=0: 1.0000")
    lines.append("  population after H: mean 0.5000 streams 30  replay W %s H0 %s H %s" % replay)
    return "\n".join(lines)


def run(*cells):
    return r.read("table 8bit P=512\n" + "\n".join(cells) + "\n")


class Classify(unittest.TestCase):
    def test_interval_touching_zero_is_parity_on_either_side(self):
        self.assertEqual(r.classify(-0.5, -1.0, 0.0), "PARITY")
        self.assertEqual(r.classify(-0.5, -1.0, -0.01), "WIN")
        self.assertEqual(r.classify(0.5, 0.0, 1.0), "PARITY")
        self.assertEqual(r.classify(0.5, 0.01, 1.0), "LOSS")

    def test_point_outside_interval_is_refused(self):
        with self.assertRaises(r.Refused):
            r.classify(2.0, -1.0, 1.0)


class KillLines(unittest.TestCase):
    def test_none_fire_on_the_base(self):
        out = run(cell())
        self.assertIn("K1 not fired", out)
        self.assertIn("K2 not fired", out)
        self.assertIn("K3 not fired", out)
        self.assertIn("K4 not fired", out)

    def test_k1_at_one_percent_and_either_side(self):
        self.assertIn("K1 not fired", run(cell(hw="+1.00% [+0.50%, +1.50%]")))
        self.assertIn("K1 FIRED (CODE reply=32)", run(cell(hw="+1.01% [+0.50%, +1.50%]")))
        # Above 1 % but parity: not a loss, so not K1.
        self.assertIn("K1 not fired", run(cell(hw="+1.50% [+0.00%, +3.00%]")))
        self.assertIn("K1 FIRED (CODE reply=32)", run(cell(hw="+1.50% [+0.01%, +3.00%]")))

    def test_k1_in_any_one_cell(self):
        out = run(cell(), cell(name="PROSE", hw="+2.00% [+1.00%, +3.00%]"))
        self.assertIn("K1 FIRED (PROSE reply=32)", out)

    def test_k2_and_k4(self):
        no_h0_win = "-0.30% [-0.50%, +0.00%]"
        self.assertIn("K2 FIRED", run(cell(hh0=no_h0_win)))
        self.assertIn("K2 not fired", run(cell(hh0="-0.30% [-0.50%, -0.01%]")))
        # K4 needs K2 and no H0 win against W.
        self.assertIn("K4 FIRED", run(cell(hh0=no_h0_win)))
        self.assertIn("K4 not fired", run(cell(hh0=no_h0_win, h0w="-0.20% [-0.60%, -0.01%]")))
        self.assertIn("K4 not fired", run(cell(h0w="-0.20% [-0.60%, +0.00%]")))
        # One winning cell of many is enough to hold K2 off.
        self.assertIn("K2 not fired", run(cell(hh0=no_h0_win), cell(name="JSONL")))

    def test_k3(self):
        self.assertIn("K3 FIRED", run(cell(hc="-1.00% [-2.00%, +0.00%]")))
        self.assertIn("K3 not fired", run(cell(hc="-1.00% [-2.00%, -0.01%]")))

    def test_k5_voids_the_run(self):
        out = run(cell(), cell(name="JSONL", replay=("true", "false", "true")))
        self.assertEqual(out[-1], "PR-REG-LEARN-1 VOID")
        self.assertTrue(any(l.startswith("K5 FIRED") for l in out))
        self.assertFalse(any(l.startswith("K1") for l in out))

    def test_refused_cells_are_published_and_take_no_part(self):
        out = run(cell(), "PROSE reply=128: REFUSED, 2 replies cannot be split")
        self.assertIn("REFUSED cell PROSE reply=128", out)

    def test_unreadable_output_is_refused(self):
        with self.assertRaises(r.Refused):
            run(cell().replace("  H vs C  -1.00% [-2.00%, -0.01%]", "  H vs C  NaN% [NaN%, NaN%]"))
        with self.assertRaises(r.Refused):
            run(cell().replace("population after H", "population"))
        with self.assertRaises(r.Refused):
            r.read("REFUSED nothing\n")
        with self.assertRaises(r.Refused):
            run(cell() + "\n  H vs W  -0.50% [-0.90%, -0.10%]")


if __name__ == "__main__":
    unittest.main()
