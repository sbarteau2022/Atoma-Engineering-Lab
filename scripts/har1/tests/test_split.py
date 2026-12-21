#!/usr/bin/env python3
"""The split rule of PR-HAR-1 Amendment 1 (revision 2), fixed vectors.

Provenance: written in this repository (2026-12-20) for the shared PR-HAR-1
adapter. Needs no suite and no network.

Usage: python3 -I -B scripts/har1/tests/test_split.py

The rule's words: bucket = first 8 bytes of SHA-256("PR-HAR-1|" + task id),
big-endian, mod 10; 0 PILOT, 1 to 2 DEV, 3 to 9 HELD-OUT. Each vector is
computed here from those words with hashlib alone, compared with a value
written down by hand from one such computation, and with split.py.
"""
import hashlib
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import split  # noqa: E402

# One known id per bucket (BFCL ids of the pinned suite), written down once.
KNOWN = {
    "multi_turn_base_15": 0,
    "multi_turn_base_1": 1,
    "multi_turn_base_9": 2,
    "multi_turn_base_2": 3,
    "multi_turn_base_28": 4,
    "multi_turn_base_0": 5,
    "multi_turn_base_5": 6,
    "multi_turn_base_3": 7,
    "multi_turn_base_10": 8,
    "multi_turn_base_4": 9,
}
# The first 8 bytes, written down, for ids of each id form the amendment names.
FIRST8 = {
    "multi_turn_base_0": "13f0e956592329f7",
    "twx|cooking|test|0": "8ea72269b6cc2ad3",
    "sciworld|boil|0": "d52fef557839e0e2",
}


def by_hand(task_id, salt="PR-HAR-1|"):
    d = hashlib.sha256((salt + task_id).encode("utf-8")).digest()
    return int.from_bytes(d[:8], byteorder="big") % 10


class Split(unittest.TestCase):
    def test_known_ids_one_per_bucket(self):
        self.assertEqual(sorted(KNOWN.values()), list(range(10)))
        for tid, want in KNOWN.items():
            self.assertEqual(by_hand(tid), want, tid)
            self.assertEqual(split.bucket(tid), want, tid)

    def test_first_eight_bytes_big_endian(self):
        for tid, hexed in FIRST8.items():
            d = hashlib.sha256(("PR-HAR-1|" + tid).encode()).digest()
            self.assertEqual(d[:8].hex(), hexed, tid)
            self.assertEqual(split.bucket(tid), int(hexed, 16) % 10, tid)
            # Little-endian would be a different number for these vectors.
            self.assertNotEqual(int.from_bytes(d[:8], "little"), int(hexed, 16))

    def test_pools(self):
        self.assertEqual(split.pool(0), "PILOT")
        self.assertEqual([split.pool(b) for b in (1, 2)], ["DEV", "DEV"])
        self.assertEqual({split.pool(b) for b in range(3, 10)}, {"HELD-OUT"})
        with self.assertRaises(ValueError):
            split.pool(10)

    def test_salt_is_part_of_the_rule(self):
        tid = "multi_turn_base_15"
        self.assertEqual(split.bucket(tid, split.SALT_V2), by_hand(tid, "PR-HAR-1|v2|"))
        with self.assertRaises(ValueError):
            split.bucket(tid, "PR-HAR-1")
        with self.assertRaises(ValueError):
            split.bucket("")


if __name__ == "__main__":
    unittest.main()
