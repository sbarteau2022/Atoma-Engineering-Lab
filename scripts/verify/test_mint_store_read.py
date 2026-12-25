#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-24, with mint_store_read.py. Tests of the reader at each
# threshold of PR-REG-MINT-1's reading and on either side of it.
# Usage: python3 -I -B scripts/verify/test_mint_store_read.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mint_store_read as r  # noqa: E402

BASE = {"pass2 VA vs V0": "-44.00% [-44.50%, -43.50%]", "pass2 WA vs W0": "-46.00% [-46.50%, -45.50%]",
        "pass1 VA vs V0": "-1.20% [-1.40%, -1.00%]", "late VA vs V0": "-2.00% [-2.30%, -1.70%]",
        "pass2 VM vs VA": "+45.00% [+44.00%, +46.00%]"}
FAILS = {"W0": (6000, 6000, 6000), "V0": (300, 280, 7), "WA": (6000, 500, 200), "VA": (1000, 500, 60),
         "VM": (1700, 2400, 60)}
POOR = "L=0: 1.0000  L=1: 1.0400  L=3: 1.0700  L=7: 3.2000  L=15: 5.5000"
GOOD = "L=0: 1.0000  L=1: 0.8700  L=3: 0.6600  L=7: 2.0000  L=15: 2.5000"
HEAD = ["workload pin %s" % r.WORKLOAD["pin"]] + [
    "workload %s streams 3 bytes 9 sha256 %s" % (k, v) for k, v in r.WORKLOAD.items() if k != "pin"]
ALL_TRUE = "W0 true V0 true WA true VA true VM true VAT true VAL true"


def cell(name="CODE", reply=32, fixed=POOR, replay=ALL_TRUE, fails=None, drop=(), **over):
    vals = dict(BASE)
    vals.update({k.replace("_", " "): v for k, v in over.items()})
    f = dict(FAILS)
    f.update(fails or {})
    lines = ["%s reply=%d fit=10 test=20 test_tokens=640" % (name, reply), "  W   steps/token 1.0000"]
    lines += ["  MINT %s %s" % (k, v) for k, v in vals.items() if k not in drop]
    lines += ["  MINT late VAL vs VA +0.10% [-0.10%, +0.30%]"]
    lines += ["  MINT failures %s pass1 %d pass2 %d exact %d" % (a, *v) for a, v in f.items() if a not in drop]
    lines.append("  MINT replay %s" % replay)
    lines.append("  fixed lengths (not arms): %s" % fixed)
    return "\n".join(lines)


def run(*cells, head=HEAD):
    return r.read("\n".join(head) + "\ntable 8bit P=512\n" + "\n".join(cells) + "\n")


class Verdicts(unittest.TestCase):
    def test_pass(self):
        out = run(cell(), cell("JSONL", fixed=GOOD, pass2_VA_vs_V0="-5.00% [-8.00%, -2.00%]"))
        self.assertEqual(out[-1], "PR-REG-MINT-1 PASS")
        self.assertIn("M1 not fired", out)

    def test_no_poor_cell_is_inconclusive(self):
        self.assertEqual(run(cell("JSONL", fixed=GOOD))[-1], "PR-REG-MINT-1 INCONCLUSIVE (no POOR cell)")

    def test_replay_false_is_void_and_reads_no_other_line(self):
        out = run(cell(replay=ALL_TRUE.replace("VA true", "VA false"), pass1_VA_vs_V0="+5.00% [+4.00%, +6.00%]"))
        self.assertEqual(out[-1], "PR-REG-MINT-1 VOID")
        self.assertFalse(any(line.startswith("M2") for line in out))

    def test_replay_of_an_arm_outside_the_lines_does_not_void(self):
        self.assertEqual(run(cell(replay=ALL_TRUE.replace("VAT true", "VAT false")))[-1], "PR-REG-MINT-1 PASS")


class M1(unittest.TestCase):
    def test_poor_cell_at_minus_twenty_holds_and_just_above_fires(self):
        self.assertIn("M1 not fired", run(cell(pass2_VA_vs_V0="-20.00% [-21.00%, -19.00%]")))
        out = run(cell(pass2_VA_vs_V0="-19.99% [-21.00%, -19.00%]"))
        self.assertIn("M1 FIRED (CODE reply=32 pass2 VA vs V0)", out)
        self.assertEqual(out[-1], "PR-REG-MINT-1 FAIL")

    def test_poor_cell_parity_fires_for_either_pair(self):
        self.assertIn("M1 FIRED (CODE reply=32 pass2 WA vs W0)", run(cell(pass2_WA_vs_W0="-30.00% [-60.00%, +0.00%]")))

    def test_good_cell_parity_holds_and_loss_fires(self):
        ok = cell("JSONL", fixed=GOOD, pass2_VA_vs_V0="+0.50% [-0.10%, +1.10%]")
        self.assertIn("M1 not fired", run(cell(), ok))
        bad = cell("JSONL", fixed=GOOD, pass2_VA_vs_V0="+0.50% [+0.01%, +1.10%]")
        self.assertIn("M1 FIRED (JSONL reply=32 pass2 VA vs V0)", run(cell(), bad))


class M2(unittest.TestCase):
    def test_loss_at_one_percent_holds_and_above_fires(self):
        self.assertIn("M2 not fired", run(cell(pass1_VA_vs_V0="+1.00% [+0.50%, +1.50%]")))
        self.assertIn("M2 FIRED (CODE reply=32)", run(cell(pass1_VA_vs_V0="+1.01% [+0.50%, +1.50%]")))

    def test_large_point_with_interval_on_zero_holds(self):
        self.assertIn("M2 not fired", run(cell(pass1_VA_vs_V0="+3.00% [+0.00%, +6.00%]")))


class M3(unittest.TestCase):
    def test_one_win_is_enough_and_none_fires(self):
        par = "-0.50% [-1.00%, +0.00%]"
        self.assertIn("M3 not fired", run(cell(), cell("PROSE", late_VA_vs_V0=par)))
        out = run(cell(late_VA_vs_V0=par), cell("PROSE", late_VA_vs_V0=par))
        self.assertIn("M3 FIRED (no win on the later half of new text)", out)


class M4(unittest.TestCase):
    def test_a_quarter_holds_and_one_more_fires(self):
        self.assertIn("M4 not fired", run(cell(fails={"VA": (1000, 500, 250)})))
        self.assertIn("M4 FIRED (CODE reply=32)", run(cell(fails={"VA": (1000, 500, 251)})))

    def test_under_the_floor_or_in_a_good_cell_it_is_not_read(self):
        self.assertIn("M4 not fired", run(cell(fails={"VA": (99, 90, 90)})))
        self.assertIn("M4 FIRED (CODE reply=32)", run(cell(fails={"VA": (100, 90, 26)})))
        self.assertIn("M4 not fired", run(cell(), cell("JSONL", fixed=GOOD, fails={"VA": (1000, 900, 900)})))


class Refusals(unittest.TestCase):
    def refused(self, *cells, head=HEAD):
        with self.assertRaises(r.Refused) as e:
            run(*cells, head=head)
        return str(e.exception)

    def test_other_workload(self):
        head = [HEAD[0]] + [h.replace("sha256 d4", "sha256 e4") for h in HEAD[1:]]
        self.assertIn("code_home", self.refused(cell(), head=head))

    def test_missing_lines(self):
        self.assertIn("late VA vs V0", self.refused(cell(drop=("late VA vs V0",))))
        self.assertIn("failures of VA", self.refused(cell(drop=("VA",))))
        self.assertIn("lacks VM", self.refused(cell(replay="W0 true V0 true WA true VA true")))

    def test_inconsistent_numbers(self):
        self.assertIn("outside its interval", self.refused(cell(pass1_VA_vs_V0="+2.00% [-1.00%, +1.00%]")))
        self.assertIn("more exact repeats", self.refused(cell(fails={"VA": (1000, 10, 11)})))

    def test_no_cell_and_twice(self):
        self.assertIn("no scored cell", self.refused())
        twice = cell() + "\n  MINT pass1 VA vs V0 -1.20% [-1.40%, -1.00%]"
        self.assertIn("printed twice", self.refused(twice))


if __name__ == "__main__":
    unittest.main()
