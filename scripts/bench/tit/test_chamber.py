# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
import importlib.util
import tempfile
import unittest
from pathlib import Path

from consolidate import learn, summarize


class Feedback(unittest.TestCase):
    def row(self, c="a", arm="module"):
        return {
            "crate": c,
            "arm": arm,
            "baseline": 2,
            "passed": 2,
            "matched": True,
            "warnings": 0,
            "groups": {"s001": ["a", "b"]},
            "detected": ["a", "b"],
        }

    def test_partial_or_noisy_evidence_abstains(self):
        row = self.row()
        self.assertEqual(summarize(row), ["s001"])
        for delta in (
            {"matched": False},
            {"detected": ["a"]},
            {"passed": 1},
            {"warnings": 1},
        ):
            self.assertEqual(summarize(row | delta), [])

    def test_holdout_and_duplicate_protection(self):
        rows = [
            self.row(c, a) | {"warnings": int(a == "include")}
            for c in "abc"
            for a in ("module", "include")
        ]
        one = learn(rows)["folds"][0]
        rows[0]["matched"] = False
        two = learn(rows)["folds"][0]
        self.assertEqual(one["scores"], two["scores"])
        self.assertNotEqual(one["verified"], two["verified"])
        with self.assertRaises(ValueError):
            learn(rows + [rows[0]])
        with self.assertRaises(ValueError):
            learn(rows[:-1])


@unittest.skipUnless(
    importlib.util.find_spec("tree_sitter_rust"), "install requirements-replay.txt"
)
class RustEdits(unittest.TestCase):
    def setUp(self):
        from refactor import Task

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = Task(
            "s001",
            "om-a",
            "foo",
            tuple(Path("crates/om-a/tests") / (s + ".rs") for s in "abc"),
        )
        (self.root / self.task.files[0]).parent.mkdir(parents=True)
        self.before = {}
        for i, p in enumerate(self.task.files):
            self.before[p] = (
                b"fn foo()->u8{"
                + str(i // 2).encode()
                + b"}\n#[test] fn run(){foo();}\n"
            )
            (self.root / p).write_bytes(self.before[p])

    def test_different_body_and_verifier_attacks(self):
        from refactor import plan, verify

        for arm in ("module", "include"):
            change = plan(self.root, self.task, arm)
            self.assertTrue(verify(self.before, change, self.task, arm))
            self.assertNotIn(self.task.files[-1], change)
            (shared,) = set(change) - set(self.before)
            for path, raw in (
                (shared, b"fn foo(){panic!()}"),
                (self.task.files[0], b""),
                (Path("../Cargo.toml"), b""),
            ):
                self.assertFalse(
                    verify(self.before, change | {path: raw}, self.task, arm)
                )

    def test_real_headers_only(self):
        from refactor import inventory, tasks

        self.assertEqual(len(list(tasks())), 34)
        self.assertNotIn("acting", inventory()["om-server"])

    def test_diagnostic_cannot_edit_an_arbitrary_path(self):
        from refactor import repair

        relative = "crates/om-a/tests/recalled/shared_foo_0.rs"
        path = self.root / relative
        path.parent.mkdir()
        path.write_text("use super::*;\n\npub fn foo(){}\n")
        hints = "warning: unused import: `super::*`\n --> /etc/recalled/other.rs:1:5"
        groups = {"s001": [relative]}
        self.assertEqual(repair(self.root, groups, hints), [])
        self.assertEqual(
            repair(self.root, groups, hints.replace("other.rs", path.name)), [relative]
        )
        self.assertEqual(path.read_text(), "pub fn foo(){}\n")


class Evidence(unittest.TestCase):
    def test_expected_panics_and_incomplete_lists(self):
        from chamber import passed_tests

        log = "     Running tests/a.rs (/build/a)\ntest x - should panic ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n"
        self.assertEqual(passed_tests(log, 1), ["tests/a.rs::x - should panic"])
        self.assertFalse(passed_tests(log, 2))
        self.assertFalse(passed_tests(log.replace("1 passed", "2 passed"), 1))

    def test_source_excerpt_is_not_a_runtime_failure(self):
        from chamber import caught

        self.assertFalse(caught('panic!("hit");\nhit\n', "hit", "x.rs"))
        log = "thread 'test' (42) panicked at test/recalled/x.rs:1:2:\nhit\n"
        self.assertTrue(caught(log, "hit", "x.rs"))
        self.assertFalse(caught(log, "hit", "y.rs"))
