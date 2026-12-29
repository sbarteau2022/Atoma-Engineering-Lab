#!/usr/bin/env python3
"""Tests of scripts/ple/bench.py that need no model, no network and no Docker.

Provenance: written in this repository (packet BENCH-1, 2026-12-28).
"""

import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import bench  # noqa: E402


class Names(unittest.TestCase):
    def test_one_task_a_line_without_notes_or_blanks(self):
        self.assertEqual(bench.names("# the set\nfirst-task\n\n  second-task  # slow\nfirst-task\n"),
                         ["first-task", "second-task"])

    def test_a_name_that_could_leave_the_folder_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "not a task's name"):
            bench.names("../elsewhere\n")


class Runs(unittest.TestCase):
    def setUp(self):
        self.out = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

    def ran(self, task, arms):
        d = self.out / task
        d.mkdir()
        for arm, body in arms.items():
            if body is not None:
                (d / arm / "submission").mkdir(parents=True)
                (d / arm / "submission" / "file").write_bytes(body)
        table = {arm: {"delivered": body is not None, "artifact": "/w/x.zip" if body is not None else None,
                       "sha256": hashlib.sha256(body).hexdigest() if body is not None else None,
                       "input_tokens": 10, "cache_read_tokens": 4, "output_tokens": 2, "seconds": 3.5,
                       "ended": "the harness said done"}
                 for arm, body in arms.items()}
        (d / "results.json").write_text(json.dumps({"task": task, "model": "m", "minutes": 5, "arms": table}))

    def test_what_was_handed_in_is_listed_task_by_task(self):
        self.ran("b-task", {"rust-solo": b"two"})
        self.ran("a-task", {"rust-solo": None})
        rows = bench.handed_in(self.out, ["a-task", "b-task", "c-task"])
        self.assertEqual([(r["task"], r["arm"], r["delivered"]) for r in rows],
                         [("a-task", "rust-solo", False), ("b-task", "rust-solo", True),
                          ("c-task", None, False)])
        self.assertEqual(rows[1]["sha256"], hashlib.sha256(b"two").hexdigest())
        self.assertEqual(rows[2]["ended"], "the run left no result")

    def test_a_file_changed_after_its_hash_was_taken_is_not_scored(self):
        self.ran("a-task", {"rust-solo": b"one"})
        [row] = bench.handed_in(self.out, ["a-task"])
        self.assertEqual(bench.kept(self.out, row), self.out / "a-task" / "rust-solo" / "submission" / "file")
        (self.out / "a-task" / "rust-solo" / "submission" / "file").write_bytes(b"other")
        with self.assertRaisesRegex(SystemExit, "is not the file that was handed in"):
            bench.kept(self.out, row)


    def test_a_task_that_was_held_back_says_why(self):
        rows = bench.handed_in(self.out, ["a-task"], {"a-task": "not started: the limit was reached"})
        self.assertEqual((rows[0]["arm"], rows[0]["ended"]), (None, "not started: the limit was reached"))

    def test_spend_is_counted_from_the_tokens_of_every_finished_run(self):
        self.ran("a-task", {"rust-solo": b"one"})
        self.ran("b-task", {"rust-solo": None, "rust-team": b"two"})
        # Each run: 6 tokens read fresh, 4 from the cache, 2 written.
        self.assertAlmostEqual(bench.spent(self.out, ["a-task", "b-task", "c-task"], (2.5, 0.1, 10.0)),
                               3 * (6 * 2.5 + 4 * 0.1 + 2 * 10.0) / 1e6)

    def test_no_task_starts_once_the_limit_is_reached(self):
        self.ran("a-task", {"rust-solo": b"one"})
        prices = (2.5e6, 0.0, 0.0)  # 15 dollars for the one run
        self.assertIsNone(bench.over(self.out, ["a-task", "b-task"], prices, 15.01))
        self.assertRegex(bench.over(self.out, ["a-task", "b-task"], prices, 15.0),
                         r"not started: about \$15\.00 is spent and the limit is \$15\.00")
        self.assertIsNone(bench.over(self.out, ["a-task", "b-task"], None, None))


class Prices(unittest.TestCase):
    def test_three_prices_a_million_tokens(self):
        self.assertEqual(bench.prices("2.5,0.1,10"), (2.5, 0.1, 10.0))

    def test_anything_else_is_refused(self):
        for said in ("2.5,0.1", "a,b,c", "2,-1,3"):
            with self.assertRaises(SystemExit):
                bench.prices(said)


class ClaudeProxy(unittest.TestCase):
    """scripts/ple/claude_proxy.yaml, read as text: CI has no YAML reader."""

    def setUp(self):
        self.lines = (pathlib.Path(bench.__file__).parent / "claude_proxy.yaml").read_text().splitlines()
        self.models = [line for line in self.lines if line.lstrip().startswith("- {model_name:")]

    def test_every_key_comes_from_the_environment(self):
        keys = [line for line in self.lines if "_key:" in line and not line.lstrip().startswith("#")]
        self.assertEqual(len(keys), len(self.models) + 1)
        for line in keys:
            self.assertRegex(line, r"_key: os\.environ/[A-Z_]+\b")

    def test_each_name_goes_to_the_same_model_at_anthropic_and_nothing_is_dropped(self):
        self.assertGreaterEqual(len(self.models), 1)
        for line in self.models:
            name = line.split("model_name:")[1].split(",")[0].strip()
            self.assertRegex(name, r"^claude-[a-z]+-\d-\d$")
            self.assertIn(f"model: anthropic/{name},", line)
            self.assertIn("drop_params: false", line)
            self.assertIn("prefix_mismatch_behavior: drop_block", line)


class Mean(unittest.TestCase):
    def test_no_file_scores_nothing_and_counts(self):
        rows = [{"arm": "rust-solo", "delivered": True, "score": 0.5},
                {"arm": "rust-solo", "delivered": False, "score": None},
                {"arm": "rust-solo", "delivered": True, "score": 1.0}]
        self.assertEqual(bench.mean(rows), (0.5, 3, 0))

    def test_a_file_the_grader_gave_no_score_for_is_left_out_and_counted_apart(self):
        rows = [{"arm": "rust-solo", "delivered": True, "score": 0.25},
                {"arm": "rust-solo", "delivered": True, "score": None}]
        self.assertEqual(bench.mean(rows), (0.25, 1, 1))

    def test_nothing_run_has_no_mean(self):
        self.assertEqual(bench.mean([]), (None, 0, 0))


if __name__ == "__main__":
    unittest.main()
