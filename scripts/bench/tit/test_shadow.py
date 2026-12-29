import importlib.util
import unittest
from unittest.mock import patch

available = all(
    importlib.util.find_spec(m) for m in ("tree_sitter", "tree_sitter_rust")
)
if available:
    from shadow_lab import (
        CRATES,
        INVERT,
        OPS,
        PARSER,
        SPLITS,
        comparisons,
        switch_expr,
        transcript,
    )
    from shadow_replay import ALL, audit, challenge, decide, flag, rank, summary


@unittest.skipUnless(available, "requires tree-sitter Rust")
class Shadow(unittest.TestCase):
    def test_prefix_and_join(self):
        bank = [{"crate": str(i), "id": i, "answer": (o, o)} for i, o in enumerate(OPS)]
        r = rank(bank, list(range(6)))
        self.assertEqual(r["awake"], [(o, o) for o in OPS[:3]])
        for arm in ["ordinary", "dream"]:
            self.assertEqual(len(set(r["awake"] + r[arm])), 6)
        for p, (a, b) in zip(r["dream"], r["sources"], strict=True):
            self.assertNotEqual(a, b)
            self.assertEqual(p, (bank[a]["answer"][0], bank[b]["answer"][1]))
        for ids in [[0, 0], [6], [-1]]:
            with self.assertRaises(ValueError):
                rank(bank, ids)

    def test_unanimity_can_only_back_off(self):
        bank = [{"crate": str(i), "id": i, "answer": (">", "<")} for i in range(10)]
        r = rank(bank, list(range(10)))
        self.assertTrue(r["unanimous"])
        self.assertEqual(r["dream"], r["ordinary"])
        self.assertEqual(r["sources"], [None] * 3)

    def test_mutant_addresses(self):
        self.assertEqual(len(CRATES), len(set(CRATES)))
        self.assertEqual(set(SPLITS), {"learn", "gate", "test"})
        expr = PARSER.parse(b"fn f(){if x == 1 && y < 2 {}}")
        tokens = list(comparisons(expr.root_node))
        self.assertEqual(len(tokens), 2)
        for slot, t in enumerate(tokens):
            arms = switch_expr(t, 23, slot).decode().split("=>")
            for p in ALL:
                key = f'Ok("{flag(23, p)}")'
                self.assertEqual(sum(a.count(key) for a in arms), 1)
                self.assertIn(key, arms[OPS.index(p[slot])])
                self.assertEqual(
                    sum(a != b for a, b in zip(p, challenge(p)[slot], strict=True)), 1
                )
        for op in OPS:
            self.assertNotEqual(op, INVERT[op])
            self.assertEqual(op, INVERT[INVERT[op]])

    def test_partial_and_duplicate_tests_rejected(self):
        log = "test x ... ok\ntest y ... FAILED\ntest result: FAILED. 1 passed; 1 failed; 0 ignored;"
        self.assertEqual(transcript(log, 101)[0], "failed")
        self.assertEqual(transcript(log, 0)[0], "invalid")
        for bad in [
            log.replace("test y", "test x"),
            log.replace("1 passed", "0 passed"),
            log.splitlines()[0],
        ]:
            self.assertEqual(transcript(bad, 101)[0], "invalid")
        with (
            patch(
                "shadow_replay.execute", return_value=("passed", [("other", False)], 1)
            ),
            self.assertRaises(ValueError),
        ):
            audit(None, None, [("x", False)], {"id": 0}, [("==", "!=")])

    def test_no_promotion_for_uncovered_wins(self):
        rows = [
            {"crate": c, "eligible": False, "dream": True, "ordinary": False}
            for c in ["a", "b"]
        ]
        self.assertFalse(decide(summary(rows)["folds"]))

    def test_single_clause_credit_and_timeout_rejected(self):
        from shadow_memory import certified

        t = {"id": 1, "crate": "a", "answer": (">", "!=")}
        s = {
            "id": 1,
            "crate": "a",
            "eligible": True,
            "runs": [
                {"plan": p, "outcome": "failed" if i else "passed"}
                for i, p in enumerate([t["answer"], *challenge(t["answer"])])
            ],
        }
        self.assertTrue(certified(t, s))
        for outcome in ("passed", "timeout", "invalid"):
            s["runs"][1]["outcome"] = outcome
            with self.assertRaises(ValueError):
                certified(t, s)
        s["runs"].pop()
        with self.assertRaises(ValueError):
            certified(t, s)

    def test_promotion_cannot_change_prefix(self):
        from shadow_memory import recall

        state = {
            "bank": [
                {"id": i, "crate": str(i), "answer": (o, o)} for i, o in enumerate(OPS)
            ],
            "folds": [],
            "extra": "ordinary",
        }
        base = recall(state, [[1, 1, 1]])[0]
        state["extra"] = "dream"
        with self.assertRaises(ValueError):
            recall(state, [[1, 1, 1]])
        state["folds"] = [{"crate": c, "wins": 1, "losses": 0} for c in ("a", "b")]
        promoted = recall(state, [[1, 1, 1]])[0]
        self.assertEqual(base["awake"], promoted["awake"])
        self.assertNotEqual(base["extra"], promoted["extra"])

    def test_markers_stay_with_their_test(self):
        from shadow_lab import sites

        log = (
            "SHADOW-HIT-99\n---- a stdout ----\nSHADOW-HIT-1\nSHADOW-HIT-1\n"
            "---- b stdout ----\nSHADOW-HIT-1\nSHADOW-HIT-2\n"
        )
        self.assertEqual(sites(log), {1: {"a", "b"}, 2: {"b"}})
