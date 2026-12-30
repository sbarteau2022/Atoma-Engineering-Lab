# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
import unittest
from dataclasses import replace

from dream import Episode, observe, sleep, winner


def episode(i, seq, status="applied", crate="a"):
    return Episode(str(i), "split", crate, status, tuple(seq))


class Dream(unittest.TestCase):
    def setUp(self):
        self.bank = [episode(1, "ABCDE"), episode(2, "BCDEF"), episode(3, "CDEFG")]
        self.key = ("split", tuple("ABCD"))
        self.path = tuple("EFG")

    def test_novel_recombination_needs_independent_observation(self):
        _, _, memory, proposals, _ = sleep(self.bank, [])
        self.assertIn((self.key, self.path), proposals)
        self.assertFalse(memory[self.key])
        _, _, memory, proposals, _ = sleep(self.bank, [episode(4, "ABCDEFG")])
        self.assertEqual(memory[self.key][self.path], 1)
        self.assertEqual(proposals[self.key, self.path][2], {"4"})
        _, _, memory, _, _ = sleep(
            self.bank, [episode(4, "ABCDEFG", "left-out-checks")]
        )
        self.assertFalse(memory[self.key])

    def test_task_boundary_and_duplicate_sessions(self):
        self.bank[1] = replace(self.bank[1], task="dedupe")
        self.assertFalse(sleep(self.bank, [])[3])
        with self.assertRaises(ValueError):
            sleep(self.bank, self.bank[:1])

    def test_repetition_does_not_manufacture_confidence(self):
        h, _ = observe([episode(1, "A" * 400), episode(2, "AAAABCD")])
        self.assertEqual(winner(h["split", tuple("AAAA")])[1], 0.5)

    def test_attack_records_source_loss_and_counterexample(self):
        recall, guarded, _, _, findings = sleep(
            [episode(1, "ABCDEFG")], [episode(2, "ABCDXYZ")]
        )
        self.assertEqual(findings[0][3], {"a": None})
        self.assertEqual(findings[0][4], [(tuple("XYZ"), ["2"])])
        self.assertEqual(winner(recall[self.key])[1], 1.0)
        self.assertEqual(winner(guarded[self.key])[1], 0.5)

    def test_test_outcomes_cannot_change_predictions(self):
        from dream import benchmark

        rows = [episode(i, "ABCDEFG", crate=str(i % 3)) for i in range(96)]
        altered = rows[:72] + [
            replace(ep, status="left-out-checks") for ep in rows[72:]
        ]
        self.assertEqual(benchmark(rows), benchmark(altered))
