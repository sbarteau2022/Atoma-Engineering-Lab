# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
import importlib.util
import unittest

available = all(
    importlib.util.find_spec(m) for m in ("tree_sitter", "tree_sitter_rust")
)
if available:
    import repair_study as study
    from repair_gate import assess, decide, partitions
    from repair_stress import check_choices
    from repair_tasks import Task


@unittest.skipUnless(available, "requires Rust grammar")
class RepairTest(unittest.TestCase):
    def task(self, a, b):
        raw = f"x{a}y&&z{b}w".encode()
        return Task(
            "crates/demo/src/test.rs",
            1,
            "(?&&?)",
            ("x", "y&&z", "w"),
            (a, b),
            raw,
            ((1, 1 + len(a)), (5 + len(a), 5 + len(a) + len(b))),
        )

    def test_variable_width_and_bad_edits(self):
        t = self.task("==", ">")
        self.assertEqual(t.restore(("<", "!=")), b"x<y&&z!=w")
        for plan in [("==",), ("==", "="), (">", ";")]:
            with self.assertRaises(ValueError):
                t.restore(plan)

    def test_indistinguishable_public_inputs(self):
        a, b = self.task("==", ">"), self.task(">", "==")
        self.assertNotEqual(a.spans, b.spans)
        self.assertEqual(study.prompt(a), study.prompt(b))
        self.assertEqual(
            study.rank(study.prompt(a), [], {}, False),
            study.rank(study.prompt(b), [], {}, False),
        )

    def test_splice_witness_and_budget(self):
        p = study.prompt(self.task("==", ">"))
        a = study.Memory(p, ("==", "=="), "a", "one")
        b = study.Memory(p, (">", ">"), "b", "two")
        self.assertFalse(study.splices([a, a], 2))
        plan = ("==", ">")
        check_choices(p, [a, b], [plan], {plan: ("one", "two", 1)})
        for bad in [("one", "one", 1), ("two", "one", 1), ("one", "two", 0)]:
            with self.assertRaises(ValueError):
                check_choices(p, [a, b], [plan], {plan: bad})
        with self.assertRaises(ValueError):
            check_choices(p, [a, b], [plan] * 4, {})

    def test_one_crate_cannot_promote(self):
        def fold(d):
            return {"wins": max(0, d), "losses": max(0, -d)}

        for values in ([], [1], [3, 0], [4, 1, -1], [0, 0]):
            self.assertFalse(decide(list(map(fold, values))))
        self.assertTrue(decide(list(map(fold, [3, 2, -1]))))

    def test_nested_holdout_never_enters_trust(self):
        p = study.prompt(self.task("==", ">"))
        bank = [
            study.Memory(p, ("==", ">"), c, c + str(i)) for c in "abc" for i in range(2)
        ]
        for c, train, held in partitions(bank):
            self.assertEqual(train, [m for m in bank if m.crate != c])
            self.assertEqual(held, [m for m in bank if m.crate == c])
        with self.assertRaises(ValueError):
            assess(bank + bank)
