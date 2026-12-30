# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
import unittest

from cloud import HOLDOUT, encode, merge, split


class Cloud(unittest.TestCase):
    def test_round_trip(self):
        merges = [(97, 98), (256, 256), (257, 0)]
        self.assertEqual(merge([1, 1, 1], (1, 1), 8), [8, 1])
        raw = b"abab\x00ab\xff"
        ids = encode(list(raw), merges)
        self.assertEqual(ids, [258, 256, 255])
        vocab = [bytes([i]) for i in range(256)]
        for a, b in merges:
            vocab.append(vocab[a] + vocab[b])
        self.assertEqual(b"".join(vocab[i] for i in ids), raw)

    def test_disjoint_crates(self):
        def item(name):
            return {"path": f"crates/{name}/src/file.rs", "tokens": [1, 2]}

        data = {"train": [item("other")], "test": [item(s) for s in HOLDOUT]}
        self.assertEqual(len(split(data)[1]), 4)
        data["train"].append(item(HOLDOUT[0]))
        with self.assertRaises(ValueError):
            split(data)
        data["train"] = [item("other")]
        data["test"][0]["tokens"] = [384]
        with self.assertRaises(ValueError):
            split(data)


class Oracle(unittest.TestCase):
    def test_against_exhaustive(self):
        from itertools import combinations

        from regret import oracle

        gains = [4.0, 2.0, -1.0, 0.4, 2.0, -0.3, 1.0, 3.0]
        for quota in range(5):
            selected = oracle(gains, quota, 0.6)
            feasible = [
                s
                for s in combinations(range(8), quota)
                if all(sum(i < j for i in s) <= int(0.6 * j) for j in range(1, 9))
            ]
            self.assertAlmostEqual(
                sum(gains[i] for i in selected),
                max(sum(gains[i] for i in s) for s in feasible),
            )
