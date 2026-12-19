#!/usr/bin/env python3
"""Checks and planted faults of scripts/docs/fold_log.py, on scratch git repositories.

Provenance: written in this repository (2026-12-18) for the follow-up to the
independent review of PR 129 (evidence/review/one-mind-mergeable-R15.txt, S3-1 to
S3-4, S3-9). Consumer: the CI gate (.github/workflows/gate.yml), which runs it
before it folds.

Usage: python3 -I -B scripts/docs/tests/test_fold_log.py

Each case copies fold_log.py into a scratch tree with a small ONE_MIND.md (§11
and §12 only) and runs it there, as a program, the way the gate and fold-log.yml
run it. The planted-fold cases load that copy as a module and replace its
insertion step with a faulty one, then run its main: the fold's own post-condition
must refuse, write nothing and delete no row file.
"""
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "fold_log.py"

DOC = """# ONE MIND

## 10. Something before

Text that a fold must not touch.

## 11. Design adjustment log

What changed and why.

| Date | Adjustment | Why |
|---|---|---|
| 2026-12-12 | First row. | First reason. |
| 2026-12-13 | Second row with `a | b` in code. | Second reason. |
| 2026-12-14 | Last row on main. | Last reason. |

---

## 12. Decommission checklist

| Repo | Done |
|---|---|
| x | no |
"""

ROW_A = "| 2026-12-18 | Row A, with `x | y` inside backticks and a \\| escaped bar. | Why A. |"
ROW_B = "| 2026-12-18 | Row B. | Why B. |"
ROW_C = "| 2026-12-19 | Row C. | Why C. |"


class Tree:
    """A scratch repository: scripts/docs/fold_log.py, ONE_MIND.md, git history."""

    def __init__(self):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="fold-log-test-"))
        (self.root / "scripts" / "docs").mkdir(parents=True)
        shutil.copy(SCRIPT, self.root / "scripts" / "docs" / "fold_log.py")
        self.doc = self.root / "ONE_MIND.md"
        self.doc.write_text(DOC)
        self.git("init", "-q", "--object-format=sha256", "-b", "main")
        self.commit("base")

    def close(self):
        shutil.rmtree(self.root)

    def git(self, *args):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
             *args],
            cwd=self.root, check=True, capture_output=True, text=True, env=env).stdout.strip()

    def commit(self, msg):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def row(self, name, line):
        d = self.root / "adjustment-log"
        d.mkdir(exist_ok=True)
        (d / name).write_text(line + "\n")

    def run(self, *args):
        p = subprocess.run([sys.executable, "-I", "-B", "scripts/docs/fold_log.py", *args],
                           cwd=self.root, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def table(self):
        t = self.doc.read_text()
        s = t.index("## 11.")
        e = t.index("\n## 12. ")
        return [l for l in t[s:e].split("\n") if l.startswith("|")]

    def load(self):
        """The scratch copy of fold_log.py as a module (its root is the scratch tree)."""
        path = self.root / "scripts" / "docs" / "fold_log.py"
        spec = importlib.util.spec_from_file_location(f"fold_log_{id(self)}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class Case(unittest.TestCase):
    def setUp(self):
        self.t = Tree()

    def tearDown(self):
        self.t.close()

    def base_rows(self):
        """The table lines of §11 in DOC: header, rule and the three rows."""
        rows = [l for l in DOC.split("\n") if l.startswith("| 2026") or l.startswith("| Date")
                or l == "|---|---|---|"]
        self.assertEqual(len(rows), 5)
        return rows


class Fold(Case):
    def test_a_fold_of_zero_rows_changes_nothing(self):
        code, out = self.t.run()
        self.assertEqual(code, 0, out)
        self.assertIn("no pending rows", out)
        self.assertEqual(self.t.doc.read_text(), DOC)

    def test_a_fold_of_one_row_adds_it_after_the_last_row_and_removes_the_file(self):
        self.t.row("2026-12-18-a.row", ROW_A)
        code, out = self.t.run()
        self.assertEqual(code, 0, out)
        self.assertIn("folded 1 row(s)", out)
        self.assertEqual(self.t.table(), self.base_rows() + [ROW_A])
        self.assertFalse((self.t.root / "adjustment-log").exists())
        # Only §11 changed: the text before and after is the same.
        new = self.t.doc.read_text()
        self.assertEqual(new.replace(ROW_A + "\n", "", 1), DOC)
        code, out = self.t.run()
        self.assertEqual((code, "no pending rows" in out), (0, True), out)

    def test_a_fold_of_two_rows_adds_them_in_file_name_order(self):
        self.t.row("2026-12-18-b.row", ROW_B)
        self.t.row("2026-12-18-a.row", ROW_A)
        code, out = self.t.run()
        self.assertEqual(code, 0, out)
        self.assertIn("folded 2 row(s)", out)
        self.assertEqual(self.t.table(), self.base_rows() + [ROW_A, ROW_B])
        self.assertFalse((self.t.root / "adjustment-log").exists())

    def test_a_row_with_a_bar_inside_backticks_is_three_cells_and_folds(self):
        self.t.row("2026-12-18-a.row", ROW_A)
        self.assertEqual(self.t.run("--check")[0], 0)
        mod = self.t.load()
        self.assertEqual(len(mod.cells(ROW_A)) - 2, 3)
        self.assertIsNone(mod.row_problem(ROW_A))
        self.assertEqual(self.t.run()[0], 0)
        self.assertEqual(self.t.table()[-1], ROW_A)

    def planted(self, fault):
        """Runs the fold with its insertion step replaced by `fault` and expects the
        post-condition to refuse, write nothing and delete no row file."""
        self.t.row("2026-12-18-a.row", ROW_A)
        self.t.row("2026-12-18-b.row", ROW_B)
        mod = self.t.load()
        honest = mod.folded
        mod.folded = lambda text, lines: fault(honest, text, lines)
        with self.assertRaises(SystemExit) as caught:
            mod.main([])
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(self.t.doc.read_text(), DOC, "the refused fold wrote the document")
        self.assertEqual(sorted(p.name for p in (self.t.root / "adjustment-log").iterdir()),
                         ["2026-12-18-a.row", "2026-12-18-b.row"])

    def test_a_planted_fold_that_drops_a_row_is_caught(self):
        self.planted(lambda honest, text, lines: honest(text, lines[1:]))

    def test_a_planted_fold_that_reorders_rows_is_caught(self):
        self.planted(lambda honest, text, lines: honest(text, lines[::-1]))

    def test_a_planted_fold_that_adds_a_line_is_caught(self):
        self.planted(lambda honest, text, lines: honest(text, lines + [ROW_C]))

    def test_a_planted_fold_that_touches_text_outside_section_11_is_caught(self):
        self.planted(lambda honest, text, lines:
                     honest(text, lines).replace("must not touch", "did touch"))

    def test_a_planted_fold_that_inserts_before_the_last_row_is_caught(self):
        def early(honest, text, lines):
            last = "| 2026-12-14 | Last row on main. | Last reason. |"
            return text.replace(last, "\n".join(lines) + "\n" + last)
        self.planted(early)


class Rows(Case):
    def refused(self, name, line, why):
        self.t.row(name, line)
        for args in (["--check"], []):
            code, out = self.t.run(*args)
            self.assertEqual(code, 1, f"{line!r} was accepted by {args}: {out}")
            self.assertIn(why, out)
        self.assertEqual(self.t.doc.read_text(), DOC)

    def test_a_row_of_four_cells_is_refused(self):
        self.refused("2026-12-18-x.row", "| 2026-12-18 | a | b | c |", "exactly 3 cells")

    def test_a_row_of_two_cells_is_refused(self):
        self.refused("2026-12-18-x.row", "| 2026-12-18 | a |", "exactly 3 cells")

    def test_a_date_that_is_not_on_the_calendar_is_refused(self):
        self.refused("2026-13-45-x.row", "| 2026-13-45 | a | b |", "calendar date")

    def test_a_short_date_is_refused(self):
        self.refused("2026-1-5-x.row", "| 2026-1-5 | a | b |", "calendar date")

    def test_an_empty_cell_is_refused(self):
        self.refused("2026-12-18-x.row", "| 2026-12-18 |  | b |", "empty")

    def test_a_trailing_space_is_refused(self):
        self.refused("2026-12-18-x.row", "| 2026-12-18 | a | b | ", "ends with ' |'")

    def test_an_unclosed_code_span_is_refused(self):
        self.refused("2026-12-18-x.row", "| 2026-12-18 | `a | b |", "not closed")

    def test_two_lines_are_refused(self):
        self.refused("2026-12-18-x.row", ROW_B + "\n" + ROW_B, "exactly one line")

    def test_a_name_whose_date_is_not_the_rows_is_refused(self):
        self.refused("2026-12-17-x.row", ROW_B, "name must start with the row's date")

    def test_a_file_that_is_not_a_row_file_is_refused(self):
        self.refused("2026-12-18-x.md", ROW_B, ".row files belong here")

    def test_an_unknown_argument_is_refused(self):
        for args in (["--check", "bogus"], ["bogus"], ["--check-pr"],
                     ["--check-pr", "HEAD", "x"], ["--fold"]):
            code, out = self.t.run(*args)
            self.assertEqual(code, 1, f"{args}: {out}")
        self.assertEqual(self.t.doc.read_text(), DOC)


class CheckPr(Case):
    def edit_table(self, old, new):
        t = self.t.doc.read_text()
        self.assertEqual(t.count(old), 1)
        self.t.doc.write_text(t.replace(old, new))

    def append(self, line):
        last = "| 2026-12-14 | Last row on main. | Last reason. |"
        self.edit_table(last, last + "\n" + line)

    def check(self, base="HEAD"):
        return self.t.run("--check-pr", base)

    def test_a_row_as_a_file_passes(self):
        self.t.row("2026-12-18-a.row", ROW_A)
        self.assertEqual(self.check()[0], 0)

    def test_a_direct_section_11_line_is_refused(self):
        self.append(ROW_B)
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("adds 1 line(s) directly", out)

    def test_a_direct_line_with_no_space_after_the_bar_is_refused(self):
        self.append("|2026-12-18 | Row B. | Why B. |")
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("adds 1 line(s) directly", out)

    def test_replacing_the_last_row_with_a_new_one_is_refused(self):
        self.edit_table("| 2026-12-14 | Last row on main. | Last reason. |", ROW_B)
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("last line", out)

    def test_removing_the_last_row_is_refused(self):
        self.edit_table("| 2026-12-14 | Last row on main. | Last reason. |\n", "")
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("last line", out)

    def test_a_correction_to_an_earlier_row_passes(self):
        self.edit_table("| First row. |", "| First row, corrected. |")
        self.assertEqual(self.check()[0], 0)

    def test_a_fold_by_hand_of_the_bases_pending_rows_passes(self):
        self.t.row("2026-12-18-a.row", ROW_A)
        self.t.row("2026-12-18-b.row", ROW_B)
        self.t.commit("main with two pending rows")
        self.assertEqual(self.t.run()[0], 0)
        code, out = self.check()
        self.assertEqual(code, 0, out)
        self.assertIn("folded by hand", out)

    def test_a_fold_by_hand_that_keeps_a_rows_file_is_refused(self):
        self.t.row("2026-12-18-a.row", ROW_A)
        self.t.commit("main with one pending row")
        self.append(ROW_A)
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("adds 1 line(s) directly", out)

    def test_a_fold_by_hand_that_adds_another_line_is_refused(self):
        self.t.row("2026-12-18-a.row", ROW_A)
        self.t.commit("main with one pending row")
        (self.t.root / "adjustment-log" / "2026-12-18-a.row").unlink()
        self.append(ROW_B)
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("adds 1 line(s) directly", out)

    def test_an_unknown_base_is_refused(self):
        code, out = self.check("no-such-revision")
        self.assertEqual(code, 1, out)

    def test_on_a_merge_ref_head_1_counts_what_the_merge_adds_and_a_stale_base_does_not(self):
        # Review S3-2: the pull request branches from `base`; main then takes two
        # folds; the merge ref is built on that main. Checked against HEAD^1 the
        # merge adds nothing to §11; checked against the event's older base it
        # would be charged with the two folded rows.
        base = self.t.git("rev-parse", "HEAD")
        self.t.git("checkout", "-q", "-b", "pr")
        self.t.row("2026-12-19-c.row", ROW_C)
        self.t.commit("pr: a row as a file")
        self.t.git("checkout", "-q", "main")
        for name, line in (("2026-12-18-a.row", ROW_A), ("2026-12-18-b.row", ROW_B)):
            self.t.row(name, line)
            self.t.commit("merge of another pull request")
            self.assertEqual(self.t.run()[0], 0)
            self.t.commit("fold")
        self.t.git("merge", "-q", "--no-ff", "--no-edit", "pr")
        self.assertEqual(self.t.git("rev-list", "--count", "--merges", "HEAD^..HEAD"), "1")
        code, out = self.check("HEAD^1")
        self.assertEqual(code, 0, out)
        code, out = self.check(base)
        self.assertEqual(code, 1, out)
        self.assertIn("adds 2 line(s) directly", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
