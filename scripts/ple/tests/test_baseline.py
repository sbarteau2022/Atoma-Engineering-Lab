#!/usr/bin/env python3
"""Tests of scripts/ple/baseline.py that need no model, no network and no Docker.

`docker` is a small shell program here that knows `cp` alone, out of a folder
that stands for the container.

Provenance: written in this repository (packet PLE-2, 2026-12-28).
"""

import hashlib
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import baseline  # noqa: E402

DOCKER = """#!/bin/sh
[ "$1" = cp ] || { echo "unexpected: $*" >&2; exit 9; }
[ "$2" = -L ] && shift
exec cp -L "$BOX${2#*:}" "$3"
"""


class Workdir(unittest.TestCase):
    def folder(self, dockerfile):
        d = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        (d / "environment").mkdir()
        (d / "environment" / "Dockerfile").write_text(dockerfile)
        return d

    def test_the_task_states_it(self):
        toml = {"environment": {"workdir": "/filesystem"}}
        self.assertEqual(baseline.workdir_of(toml, self.folder("FROM x\nWORKDIR /other\n")), "/filesystem")

    def test_else_the_last_one_of_the_dockerfile(self):
        text = "FROM x\nWORKDIR /build\nRUN true\nWORKDIR /app/files/site\n"
        self.assertEqual(baseline.workdir_of({"environment": {}}, self.folder(text)), "/app/files/site")

    def test_neither_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "working directory"):
            baseline.workdir_of({"environment": {}}, self.folder("FROM x\n"))


class Groups(unittest.TestCase):
    def test_a_round_at_a_time(self):
        self.assertEqual(baseline.groups(["a", "b"], 2, in_turn=False, together=False),
                         [["a.1", "b.1"], ["b.2", "a.2"]])

    def test_one_run_at_a_time(self):
        self.assertEqual(baseline.groups(["a", "b"], 2, in_turn=True, together=False),
                         [["a.1"], ["b.1"], ["b.2"], ["a.2"]])

    def test_every_run_at_once(self):
        self.assertEqual(baseline.groups(["a"], 3, in_turn=False, together=True), [["a.1", "a.2", "a.3"]])

    def test_a_single_run_keeps_the_plain_name(self):
        self.assertEqual(baseline.groups(["a"], 1, in_turn=False, together=False), [["a"]])


class Take(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        tool = self.dir / "bin" / "docker"
        tool.parent.mkdir()
        tool.write_text(DOCKER)
        tool.chmod(0o755)
        self.box = self.dir / "box"
        (self.box / "work").mkdir(parents=True)
        (self.dir / "out").mkdir()
        before = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(before)))
        os.environ.update(PATH=f"{tool.parent}:{os.environ['PATH']}", BOX=str(self.box))

    def test_the_file_and_its_digest(self):
        (self.box / "work" / "model.txt").write_bytes(b"a model\n")
        file, digest, where = baseline.take("box", ["/work/model.txt"], self.dir / "out")
        self.assertEqual(file.read_bytes(), b"a model\n")
        self.assertEqual(digest, hashlib.sha256(b"a model\n").hexdigest())
        self.assertEqual(where, "/work/model.txt")

    def test_a_link_is_followed(self):
        (self.box / "work" / "v2.txt").write_bytes(b"a model\n")
        (self.box / "work" / "model.txt").symlink_to("v2.txt")
        file, digest, _ = baseline.take("box", ["/work/model.txt"], self.dir / "out")
        self.assertFalse(file.is_symlink())
        self.assertEqual(digest, hashlib.sha256(b"a model\n").hexdigest())

    def test_nothing_was_written(self):
        self.assertEqual(baseline.take("box", ["/work/model.txt"], self.dir / "out"), (None, None, None))

    def test_a_stub_nobody_changed_is_not_handed_in(self):
        stub = {hashlib.sha256(b"# write me\n").hexdigest()}
        (self.box / "work" / "model.txt").write_bytes(b"# write me\n")
        self.assertEqual(baseline.take("box", ["/work/model.txt"], self.dir / "out", stub), (None, None, None))
        (self.box / "work" / "model.txt").write_bytes(b"a model\n")
        (self.dir / "second").mkdir()
        file, _, _ = baseline.take("box", ["/work/model.txt"], self.dir / "second", stub)
        self.assertEqual(file.read_bytes(), b"a model\n")

    def test_a_run_that_money_ended_is_cut_off(self):
        out = self.dir / "out"
        (out / "serve.log").write_bytes(b"")
        (out / "transcript.log").write_bytes(b"run closes\n")
        self.assertFalse(baseline.cut_off(out))
        for words in (b"spend cap reached: 17.6", b"You have reached your specified API usage limits."):
            (out / "transcript.log").write_bytes(b"the model endpoint said " + words)
            self.assertTrue(baseline.cut_off(out))

    def test_a_task_may_name_two_places_and_the_file_is_in_the_second(self):
        (self.box / "work" / "deep").mkdir()
        (self.box / "work" / "deep" / "model.txt").write_bytes(b"deep\n")
        file, _, where = baseline.take("box", ["/work/model.txt", "/work/deep/model.txt"], self.dir / "out")
        self.assertEqual(file.read_bytes(), b"deep\n")
        self.assertEqual(where, "/work/deep/model.txt")


class Recipe(unittest.TestCase):
    """A Dockerfile behind a proxy that reads TLS: the build trusts the proxy,
    and the image that comes of it is the task's own."""

    TEXT = "FROM python:3.11-slim\nCOPY requirements.txt /tmp/r.txt\nRUN pip install -r /tmp/r.txt\nWORKDIR /app\n"

    def test_without_a_proxy_it_is_built_as_it_is(self):
        self.assertEqual(baseline.recipe(self.TEXT, ca=False), self.TEXT)

    def test_the_build_is_given_the_certificate_after_the_base(self):
        lines = baseline.recipe(self.TEXT, ca=True).splitlines()
        self.assertEqual(lines[0], "FROM python:3.11-slim")
        self.assertEqual(lines[1], "COPY ca.pem /tmp/ca.pem")
        self.assertTrue(all(line.startswith("ARG ") for line in lines[2:6]), lines[:7])
        self.assertIn("ARG PIP_CERT=/tmp/ca.pem", lines)
        # Nothing of the task's own is changed or left out.
        self.assertEqual(lines[6:], self.TEXT.splitlines()[1:])

    def test_what_the_build_is_told_does_not_stay_in_the_image(self):
        self.assertNotIn("ENV ", baseline.recipe(self.TEXT, ca=True))

    def test_every_stage_is_given_it(self):
        text = "FROM a AS one\nRUN true\nFROM b\nRUN true\n"
        self.assertEqual(baseline.recipe(text, ca=True).count("COPY ca.pem /tmp/ca.pem"), 2)


class Graded(unittest.TestCase):
    def test_a_run_told_to_leave_the_grader_scores_nothing_though_it_is_there(self):
        d = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assertFalse(baseline.graded(d, no_grader=False))
        (d / "tests").mkdir()
        self.assertTrue(baseline.graded(d, no_grader=False))
        self.assertFalse(baseline.graded(d, no_grader=True))


class Fetch(unittest.TestCase):
    def test_the_grader_can_be_left_where_it_is(self):
        self.assertEqual(baseline.wanted("some-task", grader=True), ["--include", "tasks/some-task/*"])
        self.assertEqual(baseline.wanted("some-task", grader=False),
                         ["--include", "tasks/some-task/*", "--exclude", "tasks/some-task/tests/*"])


class Reward(unittest.TestCase):
    """What a grader left in /logs/verifier, as the competition's runner reads it."""

    def left(self, **files):
        d = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, text in files.items():
            (d / ".".join(name.rsplit("_", 1))).write_text(text)
        return d

    def test_a_number_in_a_text_file(self):
        self.assertEqual(baseline.reward_of(self.left(reward_txt="0.5\n")), 0.5)

    def test_a_number_in_a_json_file(self):
        self.assertEqual(baseline.reward_of(self.left(reward_json='{"reward": 0.25}\n')), 0.25)

    def test_a_zero_is_a_score_and_not_a_missing_one(self):
        self.assertEqual(baseline.reward_of(self.left(reward_json='{"reward": 0.0}\n')), 0.0)

    def test_a_grader_that_failed_gives_none_whatever_else_it_left(self):
        self.assertIsNone(baseline.reward_of(self.left(reward_json='{"reward": 1.0}', GRADER_FAILED_txt="why")))

    def test_nothing_left_is_no_score(self):
        self.assertIsNone(baseline.reward_of(self.left()))


if __name__ == "__main__":
    unittest.main()
