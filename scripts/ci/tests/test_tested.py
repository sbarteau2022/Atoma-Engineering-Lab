#!/usr/bin/env python3
"""Checks of scripts/ci/tested.py: scratch repositories, and answers in the shape GitHub gives.

The answers are handed over by a `gh` of the test's own, first on the PATH, that prints the file named after the
question and fails, as gh does, where there is none. RUN is GitHub's answer for run 51660582524 of this repository
(2026-12-24), cut to the fields the script reads.

Provenance: written in this repository (2026-12-24). Consumer: the scripts job of .github/workflows/gate.yml.
Usage: python3 -I -B scripts/ci/tests/test_tested.py
"""
import json, os, pathlib, re, subprocess, sys, tempfile, unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/ci/tested.py"
REPOSITORY = "sbarteau2022/atoma-engineering-lab"
RUN = {"id": 51660582524, "event": "pull_request", "conclusion": "success", "path": ".github/workflows/gate.yml",
       "head_repository": {"full_name": "sbarteau2022/Atoma-Engineering-Lab"}}
GH = """#!/bin/sh
[ "$1" = api ] || exit 2
file="$ANSWERS/$(printf %s "$2" | tr -c 'A-Za-z0-9\\n' _)"
cat "$file" 2>/dev/null || { echo "gh: Not Found (HTTP 404)" >&2; exit 1; }
"""


class Tested(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.root, self.answers, self.bin = (self.tmp / n for n in ("repo", "answers", "bin"))
        for d in (self.root, self.answers, self.bin):
            d.mkdir()
        (self.bin / "gh").write_text(GH)
        (self.bin / "gh").chmod(0o755)
        self.git("init", "-q", "-b", "main")
        self.commit("a", "1")
        self.git("checkout", "-q", "-b", "side")
        self.commit("b", "1")
        self.head = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "--no-ff", "-m", "m", "side")

    def git(self, *args):
        env = os.environ | {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True, text=True, env=env).stdout.strip()

    def commit(self, name, text):
        (self.root / name).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-qm", f"{name} {text}")

    def answer(self, question, value):
        text = value if isinstance(value, str) else json.dumps(value)
        (self.answers / re.sub("[^A-Za-z0-9]", "_", question)).write_text(text)

    def listed(self, *runs):
        self.answer(f"repos/{REPOSITORY}/actions/artifacts?name=crate-map-{self.name()}&per_page=100",
                    {"total_count": len(runs), "artifacts": [{"workflow_run": {"id": run}} for run in runs]})

    def run_of(self, number, **fields):
        self.answer(f"repos/{REPOSITORY}/actions/runs/{number}", RUN | {"id": number, "head_sha": self.head} | fields)

    def ask(self, *args, base="HEAD^1"):
        out = self.tmp / "out"
        out.write_text("")
        env = os.environ | {"PATH": f"{self.bin}:{os.environ['PATH']}", "ANSWERS": str(self.answers), "GITHUB_OUTPUT": str(out),
                            "GITHUB_REPOSITORY": REPOSITORY}
        r = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--root", str(self.root), "--base", base, *args],
                           capture_output=True, text=True, env=env)
        return r, dict(line.split("=", 1) for line in out.read_text().splitlines())

    def name(self, base="HEAD^1"):
        r, out = self.ask(base=base)
        self.assertEqual((r.returncode, out["run"]), (0, ""), r.stderr)
        return out["change"]

    def test_the_name_is_the_two_trees_and_not_the_commits(self):
        first = self.name()
        self.assertRegex(first, "^[0-9a-f]{64}$")
        self.git("commit", "-q", "--amend", "-m", "another message")
        self.assertEqual(self.name(), first)
        self.git("checkout", "-q", "-b", "again", "HEAD^1")
        self.git("merge", "-q", "--squash", "side")
        self.git("commit", "-qm", "squashed")
        self.assertEqual(self.name(), first)

    def test_another_tree_at_either_end_is_another_name(self):
        first = self.name()
        self.assertNotEqual(self.name(base="HEAD"), first)
        self.commit("c", "1")
        self.assertNotEqual(self.name(base="HEAD^1^1"), first)
        self.git("reset", "-q", "--hard", "HEAD^1")
        # The same tree after, on another tree before: main moved, and the pull request held that move already.
        self.assertNotEqual(self.name(base="HEAD^2"), first)

    def test_a_green_pull_request_run_of_the_change_is_found_the_newest_first(self):
        self.listed(5, 7, 7)
        self.run_of(5)
        self.run_of(7)
        r, out = self.ask("--look")
        self.assertEqual((r.returncode, out["run"], out["change"]), (0, "7", self.name()), r.stderr)
        self.assertIn(f"https://github.com/{REPOSITORY}/actions/runs/7", r.stdout)

    def test_a_run_that_does_not_stand_for_the_change_is_passed_over_and_the_reason_said(self):
        for fields, why in (({"conclusion": "failure"}, "ended in failure"), ({"conclusion": None}, "ended in None"),
                            ({"conclusion": "cancelled"}, "ended in cancelled"), ({"event": "push"}, "no pull request run"),
                            ({"path": ".github/workflows/other.yml"}, "no pull request run"), ({"head_sha": "0" * 64}, "no parent"),
                            ({"head_repository": {"full_name": "someone/atoma-engineering-lab"}}, "another repository"),
                            ({"head_repository": None}, "another repository")):
            self.listed(7)
            self.run_of(7, **fields)
            r, out = self.ask("--look")
            self.assertEqual((r.returncode, out["run"]), (0, ""), r.stderr)
            self.assertIn(why, r.stdout, fields)
            self.listed(7, 5)
            self.run_of(5)
            self.assertEqual(self.ask("--look")[1]["run"], "5", fields)

    def test_no_answer_finds_nothing_and_stops_nothing(self):
        r, out = self.ask("--look")
        self.assertEqual((r.returncode, out["run"]), (0, ""))
        self.assertIn("Not Found", r.stdout)
        self.listed()
        self.assertIn("no run kept a crate map", self.ask("--look")[0].stdout)
        self.listed(7)
        self.assertIn("run 7: gh: Not Found", self.ask("--look")[0].stdout)
        self.answer(f"repos/{REPOSITORY}/actions/runs/7", "<html>")
        self.assertIn("run 7: the answer is no JSON", self.ask("--look")[0].stdout)
        self.answer(f"repos/{REPOSITORY}/actions/artifacts?name=crate-map-{self.name()}&per_page=100", {"artifacts": [{"workflow_run": None}]})
        self.assertEqual(self.ask("--look")[1]["run"], "")

    def test_a_commit_that_is_not_there_fails_and_writes_nothing(self):
        r, out = self.ask("--look", base="0" * 64)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(out, {})


if __name__ == "__main__":
    unittest.main()
