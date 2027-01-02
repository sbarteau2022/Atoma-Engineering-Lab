"""Provenance: written here for the HyperCore profile and crossover readers.
Run with python3 -IB scripts/bench/test_hypercore.py.
"""
import csv
from io import StringIO
from pathlib import Path
import runpy
import tarfile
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


waves = runpy.run_path(str(HERE / "hypercore_wave_budget.py"))


class ArchivedTests(unittest.TestCase):
    def test_observer_comparisons_preserve_reversed_pairs_and_fail_closed(self):
        reader = runpy.run_path(str(HERE / "hypercore_observer.py"))
        pairs = reader["paired_rows"]
        for bits in (4, 8):
            data = (reader["DATA"] / f"fused-{bits}.csv").read_text()
            rows = list(csv.DictReader(data.splitlines()))
            self.assertEqual([(a["position"], b["position"]) for a, b in pairs(rows)],
                             [("0", "1"), ("3", "2"), ("5", "4"), ("6", "7")])
            for field, value in [("observer", "mirror"), ("used", "0"), ("p99_step", "64")]:
                with self.assertRaises(ValueError):
                    pairs([{**rows[0], field: value}, *rows[1:]])
            with self.assertRaises(ValueError):
                pairs(rows[:-1])
            groups = pairs(rows)
            groups[1][0]["p99_gap_ms"] = "nan"
            with self.assertRaises(ValueError):
                reader["report_pairs"]("test", groups, ["p99_gap_ms"])

    def test_prefill_requires_consistent_wins_and_intact_work(self):
        reader = runpy.run_path(str(HERE / "hypercore_observer.py"))
        verdict = reader["prefill_verdict"]
        rows = []
        for i, arm in enumerate("ABBABAAB"):
            row = dict.fromkeys(reader["STARTUP"] + reader["COSTS"], "100")
            row.update(prompt="64", new="64", position=str(i), enqueued="2016", used="1984",
                       dropped="32", p99_step="1", peak_bytes="", prefill="serial", pipelined="0")
            if arm == "B":
                row.update(prefill="pipeline", pipelined="28", ttft_ms="95")
            rows.append(row)
        self.assertTrue(verdict(rows)[1])
        for key, value in (("prefill", "serial"), ("pipelined", "27"), ("tokens_s", "nan"),
                           ("wait0_ms", "-1"), ("record3_ms", "inf"), ("peak_bytes", "0")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verdict([rows[0], {**rows[1], key: value}, *rows[2:]])
        with self.assertRaises(ValueError):
            verdict(rows[:-1])
        for key, value in (("tokens_s", "99"), ("p99_gap_ms", "101"), ("ttft_ms", "96")):
            with self.subTest(key=key):
                self.assertFalse(verdict([{**r, key: value} if r["prefill"] == "pipeline" else r
                                          for r in rows])[1])
        # The median is 80% of control, but only two of four pairs improve.
        for i, value in zip((1, 2, 4, 7), ("60", "60", "100", "100")):
            rows[i]["ttft_ms"] = value
        self.assertFalse(verdict(rows)[1])

    def test_history_worker_requires_sustained_and_reconciled_traffic(self):
        reader = runpy.run_path(str(HERE / "hypercore_observer.py"))
        with (reader["DATA"] / "http-worker.csv").open() as source:
            rows = list(csv.DictReader(source))
        pairs = reader["paired_rows"]
        self.assertEqual(len(pairs(rows, disk=True)), 4)
        for key, value in [("seconds", "6.99"), ("requests", "2"), ("p50_us", "0"),
                           ("tokens_s", "0"), ("mode", "disk")]:
            with self.assertRaises(ValueError):
                pairs([{**rows[0], key: value}, *rows[1:]], disk=True)

    def test_ablation_reader_rejects_wrong_arms_and_incomplete_blocks(self):
        reader = runpy.run_path(str(HERE / "hypercore_observer.py"))
        blocks = reader["blocks"]
        lines = (reader["DATA"] / "fusion.txt").read_text().splitlines()
        self.assertEqual(len(list(blocks(lines, 12))), 96)
        for bad in (lines[1:], [lines[1], *lines[1:]], [*lines[:-1], "12 8 false 780 10 20"]):
            with self.assertRaises(ValueError):
                list(blocks(bad, 12))


    def test_metal_decision_and_wave_budget_reproduce(self):
        folder = DATA.parent / "twins"
        with (folder / "twins.csv").open() as f:
            decisions = score(f)
        data = waves["load"](waves["ROOT"])
        for name, rows in (("summary", decisions), ("waves", waves["summarize"](data))):
            with (folder / (name + ".csv")).open() as f:
                self.assertEqual(list(csv.reader(f))[1:], [list(map(str, row)) for row in rows])
        data[8, 8, 12, "candidate"]["identity"] = None
        with self.assertRaisesRegex(ValueError, "tokens or receipts"):
            list(waves["summarize"](data))

    def test_boundary_reader_accounts_for_extra_prefill_and_demands_replay(self):
        parse = runpy.run_path(str(HERE / "hypercore_boundaries.py"))["parse"]
        # Small parser fixture only. Each wave has one prefill with no output.
        rows = []
        for i in range(20):
            w, step = divmod(i, 5)
            rows.append(f"BOUNDARY wave={w} step={step} on=true held=false enqueued={i} used={i} dropped=0")
            rows.append(f"STEP wave={w} at_ns={(i + 1) * 1000000} tokens={8 if step else 0}")
        rows.append("DONE width=8 waves=4 completions=32 tokens=128 manifest=m "
                    "tokens_sha256=t receipts_sha256=r receipts=160")
        rows.append("VERIFIED manifest=m")
        text = "\n".join(rows)
        self.assertEqual(parse(text, 66, 4, "on")[1], [1, 1, 1, 19, 19, 0])
        self.assertEqual(parse(text, 66, 4, "guard"), parse(text, 66, 4, "on"))
        discarded = text.replace("used=19 dropped=0", "used=18 dropped=1")
        parse(discarded, 66, 4, "on")
        with self.assertRaisesRegex(ValueError, "speculative work"):
            parse(discarded, 66, 4, "guard")
        for bad in (text.replace("VERIFIED manifest=m", "VERIFIED manifest=x"),
                    text.replace("used=1 ", "used=2 "), text.replace("tokens=0", "tokens=8"),
                    text.replace("on=true", "on=false"), text.replace("step=4", "step=3")):
            with self.assertRaises(ValueError):
                parse(bad, 66, 4, "on")

    def test_first_tokens_are_unique_and_obey_delivery_clocks(self):
        delivered = runpy.run_path(str(HERE / "hypercore_boundaries.py"))["delivered"]
        lines = []
        for w in range(4):
            lines.extend(f"TTFT wave={w} id={w * 8 + i + 1} ns=9" for i in range(8))
            lines.append(f"STEP wave={w} at_ns={(w + 1) * 10} tokens=8")
        text = "\n".join([*lines, "DONE wall_ns=41"])
        self.assertEqual(delivered(text), (41, 9))
        for a, b in (("id=32", "id=31"), ("wave=3 id=32", "wave=2 id=32"),
                     ("ns=9", "ns=11"), ("ns=9", "ns=0"), ("wall_ns=41", "wall_ns=39")):
            with self.assertRaises(ValueError):
                delivered(text.replace(a, b, 1))

    def test_prefill_pipeline_requires_real_queues_and_complete_costs(self):
        read = runpy.run_path(str(HERE / "hypercore_boundaries.py"))["prefill_cost"]
        rows = ["PREFILL arm=pipeline pipelined=28 peak=1536"]
        rows += [f"COST step={i} wait={i * 1000000} record=2000000 journal=3000000" for i in range(256)]
        text = "\n".join(rows)
        self.assertEqual(read(text, "pipeline"), [28, 1536, 96, 2, 3, 97, 2, 3, 98, 2, 3, 99, 2, 3])
        for wrong in [text.replace("pipelined=28", "pipelined=0"), text.replace("pipeline ", "serial "),
                      text.replace("step=255 ", "step=1 "), "\n".join(rows[:-1]), text + "\n" + rows[0]]:
            with self.assertRaises(ValueError):
                read(wrong, "pipeline")

    def test_observer_tail_excludes_wave_boundaries_and_requires_the_requested_arm(self):
        tail = runpy.run_path(str(HERE / "hypercore_boundaries.py"))["observer_tail"]
        lines = ["OBSERVER arm=mirror routes=1"]
        for w in range(4):
            for i in range(64):
                lines.append(f"STEP wave={w} at_ns={(1000*w+i)*1000000} tokens=8")
        text = "\n".join(lines)
        self.assertEqual(tail(text, "mirror"), [1, 60, 1])
        drains = "\n".join([lines[0]] + [
            f"STEP wave={w} at_ns={(1000*w+i+(50 if i == 63 else 0))*1000000} tokens=8"
            for w in range(4) for i in range(64)])
        self.assertEqual(tail(drains, "mirror"), [51, 63, 1])
        for bad in (text.replace("routes=1", "routes=0"), text.replace("mirror", "disabled"),
                    "\n".join(lines[:-1]), text + "\n" + lines[0]):
            with self.assertRaises(ValueError):
                tail(bad, "mirror")

    def test_guard_and_copy_records_reject_missing_work(self):
        readers = runpy.run_path(str(HERE / "hypercore_results.py"))
        for name, reader, field, count in (
                ("boundary-4", "boundaries", "used", 5),
                ("boundary-8", "boundaries", "dropped", 5),
                ("writeback", "copies", "calls", 6)):
            with (DATA.parent / "twins" / (name + ".csv")).open() as source:
                rows = list(csv.DictReader(source))
            check = readers[reader]
            self.assertEqual(len(list(check(rows))), count)
            with self.assertRaises(ValueError):
                list(check(rows[:-1]))
            rows[1][field] = "-1"
            with self.assertRaises(ValueError):
                list(check(rows))

    def test_bad_wave_or_close_is_refused(self):
        with tarfile.open(waves["ROOT"] / "traces-4bit.tar.xz", "r:xz") as archive:
            text = archive.extractfile("writer-4bit/b4-w8-p01-base.txt").read().decode()
        waves["process"](text, 8)
        for before, after in (("STEP ", "DROP "), ("wave=0 at_ns=", "wave=1 at_ns="),
                              ("tokens=8 ", "tokens=4 "), ("receipts=8320", "receipts=8319"),
                              ("wall_ns=", "wall_ns=0 old="), ("DONE ", "DROP ")):
            with self.assertRaises(ValueError, msg=before):
                waves["process"](text.replace(before, after, 1), 8)


if __name__ == "__main__":
    unittest.main()
