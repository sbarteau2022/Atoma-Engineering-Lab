#!/usr/bin/env python3
"""Checks and planted faults of scripts/docs/readme_block.py, on scratch files.

Provenance: written in this repository (2026-12-22) with the block editor.
Consumer: the CI gate (.github/workflows/gate.yml).

Usage: python3 -I -B scripts/docs/tests/test_readme_block.py

Each case writes a small markdown file to a scratch directory and runs the
script on it with --file, as a program, the way an agent runs it. The scratch
file is not the repository README, so check_readme.py is not run.
"""
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "readme_block.py"

DOC = """# Title

<!-- block:one -->
alpha
beta
<!-- /block:one -->

between

<!-- block:two -->
gamma gamma
<!-- /block:two -->
"""


class ReadmeBlock(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.dir.name) / "doc.md"
        self.path.write_text(DOC)

    def tearDown(self):
        self.dir.cleanup()

    def run_it(self, *args, stdin=None):
        return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--file", str(self.path), *args],
                              input=stdin, capture_output=True, text=True)

    def test_list_names_every_block_with_its_lines(self):
        r = self.run_it("list")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, "one\tlines 4-5\t10 bytes\ntwo\tlines 11-11\t11 bytes\n")

    def test_get_prints_the_body_alone(self):
        r = self.run_it("get", "one")
        self.assertEqual((r.returncode, r.stdout), (0, "alpha\nbeta\n"))

    def test_set_replaces_one_body_and_nothing_else(self):
        r = self.run_it("set", "one", stdin="new line\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.path.read_text(), DOC.replace("alpha\nbeta\n", "new line\n"))

    def test_set_to_empty_keeps_the_markers(self):
        self.assertEqual(self.run_it("set", "two", stdin="").returncode, 0)
        self.assertIn("<!-- block:two -->\n<!-- /block:two -->\n", self.path.read_text())

    def test_replace_needs_exactly_one_occurrence_in_the_block(self):
        r = self.run_it("replace", "two", "gamma", "delta")
        self.assertEqual(r.returncode, 1)
        self.assertIn("occurs 2 times", r.stderr)
        self.assertEqual(self.path.read_text(), DOC)
        r = self.run_it("replace", "two", "zeta", "delta")
        self.assertIn("occurs 0 times", r.stderr)
        r = self.run_it("replace", "one", "beta", "BETA")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.path.read_text(), DOC.replace("beta", "BETA"))

    def test_replace_does_not_reach_text_outside_the_block(self):
        r = self.run_it("replace", "two", "between", "x")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.path.read_text(), DOC)

    def test_unknown_block_is_refused_by_name(self):
        r = self.run_it("get", "three")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no block three; blocks: one, two", r.stderr)

    def test_a_new_body_may_not_carry_markers(self):
        r = self.run_it("set", "one", stdin="<!-- /block:one -->\n")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.path.read_text(), DOC)
        r = self.run_it("set", "one", stdin="<!-- block:inner -->\nx\n<!-- /block:inner -->\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn("holds a block marker", r.stderr)
        self.assertEqual(self.path.read_text(), DOC)

    def test_malformed_documents_are_refused(self):
        cases = {
            "nested": ("<!-- block:a -->\n<!-- block:b -->\n<!-- /block:b -->\n<!-- /block:a -->\n", "opens inside"),
            "twice": ("<!-- block:a -->\n<!-- /block:a -->\n<!-- block:a -->\n<!-- /block:a -->\n", "appears twice"),
            "unclosed": ("<!-- block:a -->\nx\n", "never closes"),
            "stray close": ("<!-- /block:a -->\n", "is not open"),
            "inline": ("text <!-- block:a -->\n", "not alone"),
        }
        for label, (doc, why) in cases.items():
            with self.subTest(label):
                self.path.write_text(doc)
                r = self.run_it("list")
                self.assertEqual(r.returncode, 1)
                self.assertIn(why, r.stderr)

    def test_the_repository_readme_parses(self):
        r = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "list"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("status\t", r.stdout)


if __name__ == "__main__":
    unittest.main()
