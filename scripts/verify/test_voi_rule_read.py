#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-23, with voi_rule_read.py. Tests of the reader at each
# threshold of PR-REG-VOI-1's reading and on either side of it.
# Usage: python3 -I -B scripts/verify/test_voi_rule_read.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voi_rule_read as r  # noqa: E402

KEYS = {"vwv": "V vs Wv ", "vw": "V vs W  ", "vh0": "V vs H0 ", "vc": "V vs C  ", "vv0": "V vs V0 ",
        "wvw": "Wv vs W ", "hvv0": "Hv vs V0"}
BASE = {"vwv": "-0.50% [-0.90%, -0.10%]", "vw": "-2.00% [-2.50%, -1.50%]", "vh0": "-1.00% [-1.40%, -0.60%]",
        "vc": "+0.20% [+0.10%, +0.30%]", "vv0": "-0.10% [-0.20%, -0.01%]", "wvw": "-1.50% [-1.90%, -1.10%]",
        "hvv0": "+0.05% [-0.02%, +0.12%]"}
POOR = "L=0: 1.0000  L=1: 1.0400  L=3: 1.0700  L=7: 3.2000  L=15: 5.5000"
GOOD = "L=0: 1.0000  L=1: 0.8700  L=3: 0.6600  L=7: 2.0000  L=15: 2.5000"
NEUTRAL = "L=0: 1.0000  L=1: 1.0000  L=3: 1.0700  L=7: 3.2000  L=15: 5.5000"
HEAD = ["workload pin %s" % r.WORKLOAD["pin"]] + [
    "workload %s streams 3 bytes 9 sha256 %s" % (k, v) for k, v in r.WORKLOAD.items() if k != "pin"]


def cell(name="CODE", reply=32, fixed=POOR, replay=("true",) * 6, **over):
    vals = dict(BASE)
    vals.update(over)
    lines = ["%s reply=%d fit=10 test=20 test_tokens=640" % (name, reply), "  W   steps/token 1.0000"]
    lines += ["  J12 %s %s" % (KEYS[k], v) for k, v in vals.items()]
    lines.append("  J12 replay W %s H0 %s Wv %s V0 %s V %s Hv %s" % replay)
    lines.append("  fixed lengths (not arms): %s" % fixed)
    return "\n".join(lines)


def good(**over):
    vals = {"vw": "+0.30% [-0.20%, +0.80%]"}
    vals.update(over)
    return cell("JSONL", fixed=GOOD, **vals)


def run(*cells, head=HEAD):
    return r.read("\n".join(head) + "\ntable 8bit P=512\n" + "\n".join(cells) + "\n")


class Classes(unittest.TestCase):
    def test_interval_touching_zero_is_parity_on_either_side(self):
        self.assertEqual(r.classify(-0.5, -1.0, 0.0), "PARITY")
        self.assertEqual(r.classify(-0.5, -1.0, -0.01), "WIN")
        self.assertEqual(r.classify(0.5, 0.0, 1.0), "PARITY")
        self.assertEqual(r.classify(0.5, 0.01, 1.0), "LOSS")

    def test_point_outside_interval_is_refused(self):
        with self.assertRaises(r.Refused):
            r.classify(2.0, -1.0, 1.0)

    def test_lane_classes_at_the_boundary(self):
        self.assertEqual(r.lane_class({0: 1.0, 1: 1.0001, 3: 1.2}), "POOR")
        self.assertEqual(r.lane_class({0: 1.0, 1: 1.0, 3: 1.2}), "NEUTRAL")
        self.assertEqual(r.lane_class({0: 1.0, 1: 1.2, 3: 0.9999}), "GOOD")
        with self.assertRaises(r.Refused):
            r.lane_class({0: 1.0})


class Lines(unittest.TestCase):
    def test_pass_on_the_base(self):
        out = run(cell(), good())
        for k in ("K1", "K2", "K3", "K4", "K5", "K6"):
            self.assertTrue(any(line.startswith(k + " not fired") for line in out), k)
        self.assertEqual(out[-1], "PR-REG-VOI-1 PASS")

    def test_inconclusive_without_a_good_or_a_poor_cell(self):
        self.assertTrue(run(cell())[-1].startswith("PR-REG-VOI-1 INCONCLUSIVE"))
        self.assertTrue(run(good())[-1].startswith("PR-REG-VOI-1 INCONCLUSIVE"))
        self.assertTrue(run(cell(fixed=NEUTRAL), good())[-1].startswith("PR-REG-VOI-1 INCONCLUSIVE"))

    def test_k1_a_loss_in_a_poor_cell(self):
        out = run(cell(), cell("PROSE", vw="+0.10% [+0.01%, +0.20%]"), good())
        self.assertTrue(any(line.startswith("K1 FIRED") for line in out))
        self.assertEqual(out[-1], "PR-REG-VOI-1 FAIL")

    def test_k1_three_quarters_of_the_poor_cells(self):
        parity = "-0.10% [-0.30%, +0.00%]"
        four = [cell("A"), cell("B"), cell("C"), cell("D", vw=parity)]
        self.assertEqual(run(*four, good())[-1], "PR-REG-VOI-1 PASS")
        four[2] = cell("C", vw=parity)
        out = run(*four, good())
        self.assertTrue(any(line.startswith("K1 FIRED") for line in out))
        # Five poor cells need four wins (15/4 rounded up).
        five = [cell("A"), cell("B"), cell("C"), cell("D", vw=parity), cell("E", vw=parity)]
        self.assertTrue(any(line.startswith("K1 FIRED") for line in run(*five, good())))
        five[4] = cell("E")
        self.assertEqual(run(*five, good())[-1], "PR-REG-VOI-1 PASS")

    def test_k1_does_not_read_good_cells(self):
        self.assertEqual(run(cell(), good(vw="+0.50% [+0.10%, +0.90%]"))[-1], "PR-REG-VOI-1 PASS")

    def test_k2_at_one_percent(self):
        self.assertEqual(run(cell(), good(vw="+1.00% [+0.10%, +1.90%]"))[-1], "PR-REG-VOI-1 PASS")
        out = run(cell(), good(vw="+1.01% [+0.10%, +1.90%]"))
        self.assertIn("K2 FIRED (JSONL reply=32)", out)
        # Above one percent with an interval that touches zero is parity, not a loss.
        self.assertEqual(run(cell(), good(vw="+1.50% [+0.00%, +3.00%]"))[-1], "PR-REG-VOI-1 PASS")

    def test_k3_no_win_anywhere(self):
        parity = "-0.10% [-0.30%, +0.00%]"
        out = run(cell(vwv=parity), good(vwv=parity))
        self.assertIn("K3 FIRED (no win)", out)
        self.assertEqual(run(cell(vwv=parity), good())[-1], "PR-REG-VOI-1 PASS")

    def test_k3_a_loss_above_one_percent(self):
        self.assertEqual(run(cell(), good(vwv="+1.00% [+0.20%, +1.80%]"))[-1], "PR-REG-VOI-1 PASS")
        self.assertIn("K3 FIRED (JSONL reply=32)", run(cell(), good(vwv="+1.01% [+0.20%, +1.80%]")))

    def test_k4_at_one_percent(self):
        self.assertEqual(run(cell(vc="+1.00% [+0.80%, +1.20%]"), good())[-1], "PR-REG-VOI-1 PASS")
        self.assertIn("K4 FIRED (CODE reply=32)", run(cell(vc="+1.01% [+0.80%, +1.20%]"), good()))

    def test_k5_more_losses_than_wins(self):
        loss = "+0.10% [+0.01%, +0.20%]"
        out = run(cell(vv0=loss), good(vv0=loss), cell("PROSE"))
        self.assertTrue(any(line.startswith("K5 FIRED") for line in out))
        self.assertEqual(run(cell(vv0=loss), good(), cell("PROSE", vv0=loss), cell("X"))[-1], "PR-REG-VOI-1 PASS")

    def test_k6_voids_and_reads_nothing_else(self):
        out = run(cell(replay=("true", "true", "true", "true", "false", "true")), good())
        self.assertEqual(out[-1], "PR-REG-VOI-1 VOID")
        self.assertFalse(any(line.startswith("K1") for line in out))


class Refusals(unittest.TestCase):
    def test_another_workload_is_refused(self):
        head = list(HEAD)
        head[2] = head[2][:-1] + ("0" if head[2][-1] != "0" else "1")
        with self.assertRaises(r.Refused):
            run(cell(), good(), head=head)
        with self.assertRaises(r.Refused):
            run(cell(), good(), head=HEAD[:-1])
        with self.assertRaises(r.Refused):
            run(cell(), good(), head=["workload pin 846f244"] + HEAD[1:])

    def test_a_missing_line_is_refused(self):
        text = "\n".join(HEAD) + "\n" + "\n".join(l for l in cell().splitlines() if "V vs C" not in l)
        with self.assertRaises(r.Refused):
            r.read(text)
        text = "\n".join(HEAD) + "\n" + "\n".join(l for l in cell().splitlines() if "fixed" not in l)
        with self.assertRaises(r.Refused):
            r.read(text)
        text = "\n".join(HEAD) + "\n" + "\n".join(l for l in cell().splitlines() if "replay" not in l)
        with self.assertRaises(r.Refused):
            r.read(text)

    def test_no_cell_is_refused(self):
        with self.assertRaises(r.Refused):
            r.read("\n".join(HEAD) + "\n")

    def test_a_refused_cell_is_published_and_takes_no_part(self):
        out = r.read("\n".join(HEAD) + "\nJSONL reply=128: REFUSED, 2 replies cannot be split\n" + cell() + "\n" + good())
        self.assertEqual(out[0], "REFUSED cell JSONL reply=128")
        self.assertEqual(out[-1], "PR-REG-VOI-1 PASS")


if __name__ == "__main__":
    unittest.main()
