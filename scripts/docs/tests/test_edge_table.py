#!/usr/bin/env python3
"""Checks and planted faults of scripts/docs/edge_table.py (packet SYS, task SYS-8), on a scratch tree.

Provenance: written in this repository (2026-12-24). Consumer: the CI gate (.github/workflows/gate.yml).

Usage: python3 -I -B scripts/docs/tests/test_edge_table.py
"""
import pathlib, subprocess, sys, tempfile, unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "edge_table.py"

EDGES = '''[[edge]]
n = 1
connects = "A to B"
closed_by = "Seal"
state = "Built."
receipts = ["crates/x/tests/t.rs::it_holds"]

[[edge]]
n = 2
connects = "B to C"
closed_by = "Gate"
state = "Not built."
receipts = []
'''


def run(root, *args):
    return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--root", str(root), *args],
                          capture_output=True, text=True)


class EdgeTable(unittest.TestCase):
    def tree(self, edges=EDGES, test="#[test]\nfn it_holds() {}\n"):
        d = pathlib.Path(tempfile.mkdtemp())
        (d / "evidence/system").mkdir(parents=True)
        (d / "evidence/system/edges.toml").write_text(edges)
        (d / "crates/x/tests").mkdir(parents=True)
        (d / "crates/x/tests/t.rs").write_text(test)
        (d / "README.md").write_text("x\n<!-- edge-table:begin -->\n<!-- edge-table:end -->\ny\n")
        return d

    def test_write_then_check_passes(self):
        d = self.tree()
        self.assertEqual(run(d, "--write").returncode, 0)
        r = run(d, "--check")
        self.assertEqual(r.returncode, 0, r.stdout)
        text = (d / "README.md").read_text()
        self.assertIn("| 1 | A to B | Seal | Built. | [t.rs](crates/x/tests/t.rs) |", text)
        self.assertIn("| 2 | B to C | Gate | Not built. | none yet |", text)

    def test_a_hand_edit_of_the_table_is_stale(self):
        d = self.tree()
        run(d, "--write")
        p = d / "README.md"
        p.write_text(p.read_text().replace("Not built.", "Built."))
        r = run(d, "--check")
        self.assertEqual(r.returncode, 1)
        self.assertIn("stale", r.stdout)

    def test_a_receipt_whose_test_is_gone_is_refused(self):
        d = self.tree(test="fn something_else() {}\n")
        r = run(d, "--check")
        self.assertEqual(r.returncode, 1)
        self.assertIn("has no test function it_holds", r.stdout)
        self.assertEqual(run(d, "--write").returncode, 1)

    def test_edges_out_of_order_are_refused(self):
        d = self.tree(edges=EDGES.replace("n = 2", "n = 3"))
        r = run(d, "--check")
        self.assertIn("edge 3 is in place 2", r.stdout)


if __name__ == "__main__":
    unittest.main()
