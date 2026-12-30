#!/usr/bin/env python3
"""Checks of scripts/ci/no_machine.py and of the workflow that calls it.

RUN and JOB are GitHub's answers for run 52593888784 of this repository (2026-12-29, a gate run whose Metal compile job
got no machine), cut to the fields the script reads. A `gh` of the test's own, first on the PATH, hands them over.

Provenance: written in this repository (2026-12-30). Consumer: the scripts job of .github/workflows/gate.yml.
Usage: python3 -I -B scripts/ci/tests/test_no_machine.py
"""
import json, os, pathlib, re, subprocess, sys, tempfile, unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/ci/no_machine.py"
WORKFLOWS = ROOT / ".github/workflows"
REPOSITORY = "sbarteau2022/atoma-engineering-lab"
RUN = {"id": 52593888784, "status": "completed", "conclusion": "failure", "run_attempt": 1, "workflow_id": 454207303,
       "head_branch": "claude/project-thread-h9rquv"}
JOB = {"name": "Metal kernels compile (Apple's compiler)", "conclusion": "cancelled", "runner_name": "", "steps": []}
GREEN = {"name": "scope", "conclusion": "success", "runner_name": "GitHub Actions 1", "steps": [{"name": "Check out"}]}
FAILED = {"name": "gate", "conclusion": "failure", "runner_name": "GitHub Actions 2", "steps": [{"name": "Tests"}]}
STOPPED = {"name": "suite", "conclusion": "cancelled", "runner_name": "GitHub Actions 3", "steps": [{"name": "Tests"}]}
# Cancelled with steps run but no runner name kept: it had a machine, so it is no case of want of one.
BEGUN = {"name": "suite", "conclusion": "cancelled", "runner_name": "", "steps": [{"name": "Set up job"}]}
GH = """#!/bin/sh
echo "$*" >> "$ANSWERS/asked"
file="$ANSWERS/$(printf %s "$2" | tr -c 'A-Za-z0-9\\n' _)"
cat "$file" 2>/dev/null || { echo "gh: Not Found (HTTP 404)" >&2; exit 1; }
"""


class NoMachine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.answers = pathlib.Path(tmp.name)
        (self.answers / "gh").write_text(GH)
        (self.answers / "gh").chmod(0o755)

    def answer(self, question, value):
        name = re.sub("[^A-Za-z0-9]", "_", f"repos/{REPOSITORY}/actions/{question}")
        (self.answers / name).write_text("" if value is None else json.dumps(value))

    def go(self, jobs, newest=RUN["id"], pages=None, **run):
        run = RUN | run
        self.answer(f"runs/{run['id']}", run)
        self.answer(f"workflows/{run['workflow_id']}/runs?branch=claude%2Fproject-thread-h9rquv&per_page=1", {"workflow_runs": [{"id": newest}]})
        for page, part in enumerate(pages or [jobs], 1):
            self.answer(f"runs/{run['id']}/jobs?filter=latest&per_page=100&page={page}", {"total_count": len(jobs), "jobs": part})
        self.answer(f"runs/{run['id']}/rerun-failed-jobs", None)
        env = os.environ | {"PATH": f"{self.answers}:{os.environ['PATH']}", "ANSWERS": str(self.answers), "GITHUB_REPOSITORY": REPOSITORY}
        return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), str(run["id"]), "--again"], capture_output=True, text=True, env=env)

    def started(self):
        return "rerun-failed-jobs -X POST" in (self.answers / "asked").read_text()

    def test_a_run_red_only_for_want_of_a_machine_is_started_again(self):
        r = self.go([GREEN, JOB])
        self.assertEqual((r.returncode, self.started()), (0, True), r.stderr)
        self.assertIn(JOB["name"], r.stdout)

    def test_every_other_run_is_left_alone(self):
        for jobs, more, why in (([JOB, FAILED], {}, "had a machine and failed: gate"), ([JOB, STOPPED], {}, "failed: suite"), ([JOB, BEGUN], {}, "failed: suite"),
                                ([GREEN], {}, "no job"), ([JOB], {"newest": 52593888785}, "is newer"),
                                ([JOB], {"run_attempt": 3}, "3 attempts"), ([JOB], {"conclusion": "cancelled"}, "ended in cancelled"),
                                ([JOB], {"status": "in_progress", "conclusion": None}, "in_progress")):
            with self.subTest(why):
                r = self.go(jobs, **more)
                self.assertEqual((r.returncode, self.started()), (0, False), r.stderr)
                self.assertIn(why, r.stdout)

    def test_a_failure_on_the_second_page_of_jobs_is_seen(self):
        self.assertIn("failed: gate", self.go([JOB, FAILED], pages=[[JOB], [FAILED]]).stdout)
        self.assertFalse(self.started())

    def test_what_github_refuses_is_said(self):
        env = os.environ | {"PATH": f"{self.answers}:{os.environ['PATH']}", "ANSWERS": str(self.answers), "GITHUB_REPOSITORY": REPOSITORY}
        r = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "1", "--again"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 1)
        self.assertIn("HTTP 404", r.stderr)

    def test_the_workflow_watches_every_workflow_that_asks_for_a_mac(self):
        watched = re.search(r"^    workflows: \[(.*?)\]", (WORKFLOWS / "no-machine.yml").read_text(), re.M | re.S).group(1)
        asks = [re.search(r"^name: (.+)$", text, re.M).group(1) for text in (p.read_text() for p in sorted(WORKFLOWS.glob("*.yml")))
                if re.search(r"^ +runs-on: (macos|xcode)", text, re.M)]
        self.assertIn("gate", asks)
        self.assertEqual(sorted(w.strip() for w in watched.replace("\n", " ").split(",")), sorted(asks))

    def test_the_workflow_runs_mains_script_only(self):
        # Its token may start runs, so nothing of the run's own branch is checked out.
        text = (WORKFLOWS / "no-machine.yml").read_text()
        self.assertNotIn("head_branch", text)
        self.assertNotIn("head_sha", text)
        self.assertNotIn("ref:", text)


if __name__ == "__main__":
    unittest.main()
