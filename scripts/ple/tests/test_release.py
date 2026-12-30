"""Offline tests of PLE commit review and dev reporting.

Provenance: written in this repository, 2026-12-30.
"""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dev_report
import preflight


class Release(unittest.TestCase):
    def test_review_only_sees_commit(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "src"
            dst = Path(folder) / "dst"
            subprocess.run(["git", "init", "-q", src], check=True)
            file = src / "harness.py"
            file.write_text("committed")
            subprocess.run(["git", "add", "."], cwd=src, check=True)
            subprocess.run(["git", "-c", "user.email=test@example.invalid", "-c", "user.name=test",
                            "commit", "-qm", "base"], cwd=src, check=True)
            file.write_text("changed")
            (src / "artifacts").mkdir()
            (src / "artifacts" / "local").touch()
            preflight.snapshot(src, "HEAD", dst)
            self.assertEqual((dst / file.name).read_text(), "committed")
            self.assertFalse((dst / "artifacts").exists())

    def test_manifest(self):
        p = dict(manifest="ok", dev_set="same", harness="same", edited=[])
        task = dict(status="ok", warnings=[], problems=[])
        report = dict(provenance=p, problems=[], warnings=[], accepted=True, tasks=[task] * 29)
        self.assertFalse(list(preflight.issues(report)))
        self.assertTrue(list(preflight.issues(dict(report, tasks=[task]))))
        for change in [dict(edited=["x"]), dict(harness="changed"), dict(dev_set="other"), dict(manifest="missing")]:
            self.assertTrue(list(preflight.issues(dict(report, provenance=p | change))))
        for change in [dict(status="empty"), dict(status="missing"), dict(warnings=["older"])]:
            self.assertTrue(list(preflight.issues(dict(report, tasks=[task | change] + [task] * 28))))

    def setUp(self):
        self.roster = {str(i): "checks" for i in range(29)}
        self.data = dict(submission="demo", model="test", judge_model="test", date="today",
                         score=1, complete=True, unmeasured=[],
                         tasks=[dict(id=k, measured=True, score=1, kind="ok") for k in self.roster])

    def test_partial_checkpoint(self):
        self.assertTrue(dev_report.summary(self.roster, self.data)[1])
        self.data["tasks"] = self.data["tasks"][:3]
        self.assertFalse(dev_report.summary(self.roster, self.data)[1])
        self.data["tasks"][0].update(measured=False, score=0)
        self.data["tasks"][1].update(score=0)
        self.data.update(complete=False, unmeasured=["0"], score=1/3)
        text, done = dev_report.summary(self.roster, self.data)
        self.assertFalse(done)
        self.assertIn("| All | 29 | 2 | 1 | 1 | 26 | 0.500000 | 0.034483 |", text)

    def test_invalid_rows(self):
        for change in [dict(id="1"), dict(id="other"), dict(score=float("nan")), dict(measured=False)]:
            with self.assertRaises(ValueError):
                dev_report.summary(self.roster, dict(self.data, tasks=[
                    self.data["tasks"][0] | change, *self.data["tasks"][1:]]))


if __name__ == "__main__":
    unittest.main()
