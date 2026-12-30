# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
import unittest
from dataclasses import replace

from dream import Episode
from tiled_recall import records, vote


class Prefixes(unittest.TestCase):
    def test_next_three_calls_and_outcomes_are_hidden(self):
        first = Episode(
            "s001",
            "dedupe",
            "om-a",
            "applied",
            ("shell", "file_read", "shell", "shell", "a", "b", "c"),
        )
        other = replace(
            first, status="left-out-checks", tools=first.tools[:4] + ("d", "e", "f")
        )
        (a,) = records([first])
        (b,) = records([other])
        self.assertNotEqual(a[3], b[3])
        self.assertEqual(a[-1], b[-1])
        self.assertEqual(a[2], b[2])

    def test_only_nearest_witness_from_each_session_votes(self):
        def row(i, name):
            ep = Episode(
                str(i), "split", "om-a", "applied", ("shell",) * 4 + (name,) * 3
            )
            return next(records([ep]))

        rows = [row(1, "shell")] * 8 + [row(2, "file_read"), row(3, "file_read")]
        self.assertEqual(vote(rows, True), ("file_read",) * 3)
