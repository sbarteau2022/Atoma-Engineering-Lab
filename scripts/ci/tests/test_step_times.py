#!/usr/bin/env python3
"""Checks of scripts/ci/step_times.py on a jobs listing written here by hand, in the shape GitHub gives.

Provenance: written in this repository (2026-12-24). Consumer: the scripts job of the CI gate (.github/workflows/gate.yml).
Usage: python3 -I -B scripts/ci/tests/test_step_times.py
"""
import json, pathlib, subprocess, sys, tempfile, unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/ci/step_times.py"
sys.path.insert(0, str(SCRIPT.parent))
import step_times  # noqa: E402

LISTING = {"jobs": [
    {"name": "gate", "conclusion": "success", "started_at": "2026-12-24T09:14:03Z", "completed_at": "2026-12-24T09:19:40Z",
     "steps": [
         {"name": "Check out", "conclusion": "success", "started_at": "2026-12-24T09:14:04Z", "completed_at": "2026-12-24T09:14:06Z"},
         {"name": "Tests", "conclusion": "success", "started_at": "2026-12-24T09:14:06.000Z", "completed_at": "2026-12-24T09:16:35.000Z"},
         {"name": "Mutants", "conclusion": "skipped", "started_at": "2026-12-24T09:16:35Z", "completed_at": "2026-12-24T09:17:40Z"},
         {"name": "Still running", "conclusion": None, "started_at": "2026-12-24T09:17:40Z", "completed_at": None},
         {"name": "Exactly three", "conclusion": "failure", "started_at": "2026-12-24T09:17:40Z", "completed_at": "2026-12-24T09:17:43Z"},
     ]},
    {"name": "native", "conclusion": "skipped", "started_at": "2026-12-24T09:14:03Z", "completed_at": "2026-12-24T09:14:03Z", "steps": []},
    {"name": "over midnight", "conclusion": "failure", "started_at": "2026-12-24T23:59:30Z", "completed_at": "2026-12-25T00:00:40Z"},
    {"name": "queued", "conclusion": None, "started_at": None, "completed_at": None, "steps": []},
]}


class StepTimes(unittest.TestCase):
    def test_a_job_that_ran_gives_its_own_line_and_one_for_each_step_of_three_seconds_or_more(self):
        self.assertEqual(step_times.rows(7, LISTING), [
            ("7", "-", "-", 53197, ""),
            ("7", "gate", "-", 337, "success"),
            ("7", "gate", "Tests", 149, "success"),
            ("7", "gate", "Exactly three", 3, "failure"),
            ("7", "over midnight", "-", 70, "failure"),
        ])

    def test_a_skipped_step_is_left_out_however_long_its_times_say_it_took(self):
        self.assertNotIn("Mutants", [row[2] for row in step_times.rows(7, LISTING)])

    def test_seconds_reads_both_of_the_timestamp_forms_and_gives_none_without_an_end(self):
        self.assertEqual(step_times.seconds("2026-12-24T09:14:06.000Z", "2026-12-24T09:16:35Z"), 149)
        self.assertIsNone(step_times.seconds("2026-12-24T09:14:06Z", None))
        self.assertIsNone(step_times.seconds(None, "2026-12-24T09:14:06Z"))

    def run_script(self, *args):
        return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), *args], capture_output=True, text=True)

    def test_saved_answers_are_read_back_and_printed_tab_separated(self):
        with tempfile.TemporaryDirectory() as tmp:
            (pathlib.Path(tmp) / "7.json").write_text(json.dumps(LISTING))
            done = self.run_script("--saved", tmp, "7")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines()[:3], ["7\t-\t-\t53197\t", "7\tgate\t-\t337\tsuccess", "7\tgate\tTests\t149\tsuccess"])
        self.assertEqual(len(done.stdout.splitlines()), 5)

    def test_the_run_line_counts_from_the_first_start_to_the_last_end_of_the_jobs_that_ran(self):
        two = {"jobs": [
            {"name": "late", "conclusion": "success", "started_at": "2026-12-24T09:10:00Z", "completed_at": "2026-12-24T09:20:00Z"},
            {"name": "early", "conclusion": "success", "started_at": "2026-12-24T09:05:00Z", "completed_at": "2026-12-24T09:06:00Z"},
            {"name": "never ran", "conclusion": "skipped", "started_at": "2026-12-24T08:00:00Z", "completed_at": "2026-12-24T10:00:00Z"},
        ]}
        self.assertEqual(step_times.rows(9, two)[0], ("9", "-", "-", 900, ""))
        self.assertEqual(step_times.rows(9, {"jobs": [two["jobs"][2]]}), [])

    def test_a_run_with_jobs_carried_from_an_earlier_attempt_gets_no_span(self):
        """GitHub's listing of run 51537732043, cut to three jobs: two carried from attempt 1, one run again."""
        job = lambda name, created, started, completed: {"name": name, "conclusion": "success", "created_at": created,
                                                         "started_at": started, "completed_at": completed}
        again = job("Metal kernels compile", "2026-12-24T08:37:53Z", "2026-12-24T08:37:56Z", "2026-12-24T08:39:23Z")
        mixed = {"jobs": [again,
                          job("scope", "2026-12-24T08:38:02Z", "2026-12-24T07:38:34Z", "2026-12-24T07:39:08Z"),
                          job("om-mind", "2026-12-24T08:37:59Z", "2026-12-24T07:39:14Z", "2026-12-24T07:56:39Z")]}
        self.assertEqual(step_times.rows(5, mixed), [
            ("5", "-", "-", "-", "attempts mixed"),
            ("5", "Metal kernels compile", "-", 87, "success"),
            ("5", "scope", "-", 34, "success"),
            ("5", "om-mind", "-", 1045, "success"),
        ])
        # The rule is any one job, wherever it is listed, whatever its conclusion and however small the gap: one
        # carried job that failed, listed first, created five seconds after it started, and the job run again last.
        one = dict(job("scope", "2026-12-24T07:38:39Z", "2026-12-24T07:38:34Z", "2026-12-24T07:39:08Z"), conclusion="failure")
        self.assertEqual(step_times.rows(5, {"jobs": [one, again]}), [
            ("5", "-", "-", "-", "attempts mixed"),
            ("5", "scope", "-", 34, "failure"),
            ("5", "Metal kernels compile", "-", 87, "success"),
        ])
        # One attempt: every job is created before it starts, or in the same second.
        same = job("scope", "2026-12-24T08:37:56Z", "2026-12-24T08:37:56Z", "2026-12-24T08:38:30Z")
        self.assertEqual(step_times.rows(5, {"jobs": [again, same]})[0], ("5", "-", "-", 87, ""))
        # A skipped job that was carried over does not count: it did not run in either attempt.
        skipped = dict(job("native", "2026-12-24T08:38:02Z", "2026-12-24T07:38:34Z", "2026-12-24T07:38:34Z"), conclusion="skipped")
        self.assertEqual(step_times.rows(5, {"jobs": [again, skipped]})[0], ("5", "-", "-", 87, ""))

    def test_a_run_that_is_still_going_gets_no_span(self):
        """The jobs that have ended are not the run: one job going, or one not started, and the line says so."""
        job = lambda name, status, started, completed: {"name": name, "status": status, "started_at": started,
                                                         "conclusion": "success" if completed else None, "completed_at": completed}
        done = job("scope", "completed", "2026-12-24T11:26:20Z", "2026-12-24T11:26:50Z")
        gate = job("gate", "completed", "2026-12-24T11:27:00Z", "2026-12-24T11:36:16Z")
        for other in (job("om-mind", "in_progress", "2026-12-24T11:27:13Z", None), job("om-mind", "queued", None, None)):
            for jobs in ([done, gate, other], [other, done, gate]):
                self.assertEqual(step_times.rows(3, {"jobs": jobs}), [
                    ("3", "-", "-", "-", "in progress"),
                    ("3", "scope", "-", 30, "success"),
                    ("3", "gate", "-", 556, "success"),
                ])
        # Every job ended: the span, whether the listing gives a status or not (a saved listing may not).
        self.assertEqual(step_times.rows(3, {"jobs": [done, gate]})[0], ("3", "-", "-", 596, ""))
        skipped = dict(job("native", "completed", "2026-12-24T11:26:20Z", "2026-12-24T11:26:20Z"), conclusion="skipped")
        self.assertEqual(step_times.rows(3, {"jobs": [done, gate, skipped]})[0], ("3", "-", "-", 596, ""))
        # A run still going with jobs carried over is still going: that is said first.
        late = dict(done, created_at="2026-12-24T12:26:20Z")
        self.assertEqual(step_times.rows(3, {"jobs": [late, job("om-mind", "in_progress", "2026-12-24T12:27:13Z", None)]})[0],
                         ("3", "-", "-", "-", "in progress"))
        # Nothing ended yet: nothing to print.
        self.assertEqual(step_times.rows(3, {"jobs": [job("om-mind", "queued", None, None)]}), [])

    def test_a_call_that_names_no_run_or_no_repository_prints_the_usage_and_fails(self):
        for args in ([], ["owner/name"], ["owner/name", "seven"], ["no-slash", "7"], ["--saved", "/nowhere"]):
            done = self.run_script(*args)
            self.assertNotEqual(done.returncode, 0, args)
            self.assertIn("step_times.py <owner>/<repository> <run id>...", done.stderr, args)


if __name__ == "__main__":
    unittest.main()
