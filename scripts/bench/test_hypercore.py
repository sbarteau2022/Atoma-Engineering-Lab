"""Provenance: written here for the HyperCore profile and crossover readers.
Run with python3 -IB scripts/bench/test_hypercore.py.
"""
from io import StringIO
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "evidence/hypercore/routes"
routes = runpy.run_path(str(HERE / "hypercore_routes.py"))
audit = routes["audit"]
score = runpy.run_path(str(HERE / "hypercore_twins.py"))["score"]


class RouteTests(unittest.TestCase):
    def test_row_reuse_and_invalidation(self):
        rows = audit((DATA / "reordered.txt").read_text().splitlines())
        self.assertEqual([x["producer"] for x in rows], [103, 103, 106, 112, 112])
        self.assertEqual([x["generation"] for x in rows], [1, 2, 3, 5, 6])
        self.assertEqual([x["next_use"] for x in rows], ["claimed", "claimed", "unclaimed",
                                                         "claimed", "unclaimed"])
        self.assertTrue(all(r["library"] == 16 for r in rows))
        dropped = audit((DATA / "freed.txt").read_text().splitlines())
        self.assertEqual(len(dropped), 12)
        self.assertTrue(all(r["next_use"] == "unclaimed" for r in dropped))

    def test_reject_stale_or_inconsistent_profiles(self):
        data = (DATA / "reordered.txt").read_text()
        for old, new in [
                ("generation=2 producer=103", "generation=2 producer=106"),
                ("generation=5 producer=112", "generation=4 producer=112"),
                ("few8=0", "few8=1"), ("qmv4=0", "qmv4=1"),
                ("next_build_ms=", "next_build_ms=99999"),
                ("ahead_hit=1", "ahead_hit=0"), ("library=16", "library=0"),
                ("library=16", "library=16 library=1")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                audit(data.replace(old, new, 1).splitlines())
        with self.assertRaises(ValueError):
            audit(data.splitlines()[1:])

    def test_only_exact_matrix_shapes_can_match(self):
        line = (DATA / "reordered.txt").read_text().splitlines()[0]
        line = line.replace("library=16", "library=0").replace("few4=0", "few4=3")
        line = line.replace("metal_shapes=-", "metal_shapes=4:1536:4096:few:2,4:4096:1536:few:1")
        rows = audit([line])
        routes["match_twins"](rows, [[4, 2, 1536, 4096, "probe"], [4, 8, 4096, 1536, "probe"]])
        self.assertEqual(rows[0]["matched_few_products"], 2)
        self.assertEqual(rows[0]["probe_generic_products"], 2)
        for bad in ("4:1536:4096:few:1", "4:513:4096:few:3",
                    "4:1536:4096:few:2,4:1536:4096:few:1"):
            with self.assertRaises(ValueError):
                audit([line.split("metal_shapes=")[0] + "metal_shapes=" + bad])

    def test_gate(self):
        rows = ["bits,rows,cols,out,block,pos,route,calls,ns"]
        for bits, width in [(4, 2), (4, 3), (4, 4), (4, 8), (8, 8)]:
            for cols, out in [(1024, 1024), (1536, 4096), (4096, 1536)]:
                for b in range(12):
                    for i, k in enumerate("ABBA" if b % 2 == 0 else "BAAB"):
                        sample = "generic,16,95" if k == "A" else "few,16,100"
                        rows.append(f"{bits},{width},{cols},{out},{b},{i},{sample}")
        text = "\n".join(rows)
        verdicts = score(StringIO(text))
        self.assertEqual(len(verdicts), 15)
        self.assertTrue(all(v[-1] == "probe" for v in verdicts))
        # Two outliers in the first block veto an otherwise winning candidate.
        bad = text.replace("generic,16,95", "generic,16,101", 2)
        self.assertEqual(score(StringIO(bad))[0][-1], "hold")
        for invalid in (text + "\n" + rows[-1], "\n".join(rows[:-1]),
                        text.replace("generic", "few", 1), text.replace(",95", ",0", 1)):
            with self.assertRaises(ValueError):
                score(StringIO(invalid))


if __name__ == "__main__":
    unittest.main()
