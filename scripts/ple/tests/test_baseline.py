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
exec cp "$BOX${2#*:}" "$3"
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
        file, digest = baseline.take("box", "/work/model.txt", self.dir / "out")
        self.assertEqual(file.read_bytes(), b"a model\n")
        self.assertEqual(digest, hashlib.sha256(b"a model\n").hexdigest())

    def test_nothing_was_written(self):
        self.assertEqual(baseline.take("box", "/work/model.txt", self.dir / "out"), (None, None))


if __name__ == "__main__":
    unittest.main()
