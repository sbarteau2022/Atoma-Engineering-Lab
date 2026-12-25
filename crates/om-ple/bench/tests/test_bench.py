"""Tests of the task-side scripts: run with `python3 -I -B test_bench.py`.

Every fault below is planted in files these tests write themselves; no file of
any benchmark is used. Provenance: written in this repository (FLOW-1).
"""

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from fractions import Fraction as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import calc  # noqa: E402
import contract  # noqa: E402
import facts  # noqa: E402
import flow  # noqa: E402


class Folder(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = pathlib.Path(t.name)

    def put(self, name, text):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        return path


class Facts(Folder):
    def test_a_table_keeps_the_characters_and_the_place(self):
        self.put("in/loads.csv", "beam,span_ft,load_psf\nB1,30.50,\"1,250\"\n")
        got = [r for r in facts.read(self.dir / "in") if r["kind"] == "fact"]
        load = next(r for r in got if r["name"] == "load_psf")
        self.assertEqual((load["value"], load["unit"], load["place"]), ("1,250", "psf", "line 2, load_psf"))
        self.assertEqual(next(r for r in got if r["name"] == "span_ft")["value"], "30.50")

    def test_a_quoted_line_break_does_not_move_later_places(self):
        self.put("in/a.csv", 'id,note\nA,"one\ntwo"\nB,x\n')
        got = {r["subject"]: r["place"] for r in facts.read(self.dir / "in") if r.get("name") == "note"}
        self.assertEqual(got["B"], "line 4, note")

    def test_what_cannot_be_read_is_said(self):
        self.put("in/a.csv", "id,v\nA,1,2\nB,2\n")
        self.put("in/b.pdf", b"%PDF-1.7")
        self.put("in/c.csv", "")
        self.put("in/d.json", "{")
        self.put("in/e.csv", b"id,v\nA,\0\n")
        unread = {r["doc"] for r in facts.read(self.dir / "in") if r["kind"] == "unread"}
        self.assertEqual(unread, {"a.csv", "b.pdf", "c.csv", "d.json", "e.csv"})

    def test_marks_come_from_name_and_title_and_not_from_the_body(self):
        self.put("in/plan_SUPERSEDED.csv", "a,b\n1,2\n")
        self.put("in/rev_c.md", "# Procedure C\n\nRevision B is superseded and void.\n")
        docs = {r["doc"]: r for r in facts.read(self.dir / "in") if r["kind"] == "doc"}
        self.assertEqual(docs["plan_SUPERSEDED.csv"]["marks"], ["superseded"])
        self.assertEqual(docs["rev_c.md"]["marks"], [])
        self.assertTrue(docs["rev_c.md"]["look"])

    def test_prose_numbers_carry_their_clause(self):
        self.put("in/p.md", "# P\n\n4.2 The gap is at most **14 inches** at the face.\n")
        got = [r for r in facts.read(self.dir / "in") if r["kind"] == "fact" and r["value"] == "14"]
        self.assertEqual((got[0]["subject"], got[0]["unit"]), ("4.2", "inches"))

    def test_mixed_numbers_and_fractions_run_together(self):
        self.put("in/p.md", "(a) The gap shall not exceed 9 1/2 inches, nor the lap 6-3/4 inches.\n\n"
                            "(b) The space shall not exceed 91⁄2 inches (24.1 cm).\n")
        got = facts.read(self.dir / "in")
        values = [r["value"] for r in got if r["kind"] == "fact"]
        self.assertEqual(values[:2], ["9 1/2", "6-3/4"])
        self.assertEqual([float(facts.number(v)) for v in values[:2]], [9.5, 6.75])
        self.assertIsNone(facts.number("91⁄2"))
        why = [r["why"] for r in got if r["kind"] == "unread"]
        self.assertEqual(len(why), 1)
        self.assertIn("9 1/2", why[0])

    def test_every_sentence_that_binds_is_a_duty(self):
        self.put("in/p.md", "# P\n\n(a) Posts are steel. Each post shall bear on\na plate. Paint is free.\n\n"
                            "(b) The gap must not exceed 14 inches.\n\nNo more than two lifts at once.\n")
        got = [(r["clause"], r["text"]) for r in facts.read(self.dir / "in") if r["kind"] == "duty"]
        self.assertEqual(got, [("(a)", "Each post shall bear on a plate."), ("(b)", "(b) The gap must not exceed 14 inches."),
                               ("(b)", "No more than two lifts at once.")])

    def test_two_documents_that_differ_are_found_and_equal_numbers_are_not(self):
        self.put("in/a.csv", "id,days\nX,4\nY,2.0\n")
        self.put("in/b.csv", "id,days\nX,2\nY,2\n")
        found = facts.disagreements(facts.read(self.dir / "in"))
        self.assertEqual([g[0]["subject"] for g in found], ["X"])

    def test_the_form_check_refuses_a_value_that_is_not_in_its_text(self):
        self.put("in/a.csv", "id,days\nX,4\n")
        records = facts.read(self.dir / "in")
        self.assertEqual(facts.faults(records), [])
        records[-1]["value"] = "5"
        self.assertTrue(facts.faults(records))

    def test_a_reading_of_the_other_readers_takes_the_place_of_unread(self):
        path = self.put("in/s.xlsx", b"PK\x03\x04sheet")
        records = facts.read(self.dir / "in")
        self.assertEqual([r["kind"] for r in records], ["doc", "unread"])
        reading = {"document": str(path), "sha256": records[0]["sha256"], "revision_hints": [], "unread": [],
                   "facts": [{"kind": "cell", "value": "12.5", "unit": "kW", "source_text": "12.5 kW",
                              "place": {"sheet": "S", "cell": "B2", "column_header": "load"}}]}
        got = facts.take(self.dir / "in", records, [reading])
        self.assertEqual(facts.faults(got), [])
        self.assertEqual((got[1]["value"], got[1]["place"]), ("12.5", "sheet S, cell B2, column_header load"))
        with self.assertRaises(ValueError):
            facts.take(self.dir / "in", records, [{**reading, "sha256": "0"}])


class Calc(Folder):
    def book(self, *entries):
        b = calc.Book()
        for e in entries:
            b.add(e)
        return b

    q = {"given": "q", "value": "100", "unit": "psf", "source": "a.csv"}
    a = {"given": "a", "value": "144", "unit": "in^2", "source": "a.csv"}

    def refuse(self, *entries, says):
        with self.assertRaises(calc.Refused) as e:
            self.book(*entries)
        self.assertIn(says, str(e.exception))

    def test_units_convert_exactly(self):
        b = self.book(self.q, self.a, {"line": "P", "formula": "q*a", "unit": "lb"})
        self.assertEqual(b.value("P"), F(100))
        self.assertEqual(b.value("P", "kip"), F(1, 10))

    def test_published_conversions(self):
        # NIST SP 811, B.8: psi, horsepower as 550 ft lbf/s, gallon per minute.
        for unit, to, value in (("psi", "Pa", 6894.757), ("ft*lb/s", "W", 1.355818), ("gpm", "m^3/s", 6.309020e-5),
                                ("lb", "N", 4.448222), ("kip", "kN", 4.448222)):
            b = self.book({"given": "x", "value": "1", "unit": unit, "source": "definition: one"})
            self.assertAlmostEqual(float(b.value("x", to)) / value, 1, places=6)

    def test_refusals(self):
        line = lambda f, u="lb": {"line": "P", "formula": f, "unit": u}  # noqa: E731
        self.refuse(self.q, line("q+q"), says="units do not agree")
        self.refuse(self.q, self.a, line("q+a"), says="units do not agree")
        self.refuse(self.q, self.a, line("q*a*1.6"), says="needs a source")
        self.refuse(self.q, line("q*b"), says="not a line")
        self.refuse({"given": "q", "value": "1", "unit": "ft"}, says="no source")
        self.refuse(self.q, self.q, says="already")
        self.refuse(self.q, line("__import__('os')"), says="not arithmetic")
        self.refuse(self.q, line("q/0"), says="division by zero")
        # A broken power of a negative number is refused by name, not left to
        # decimal's own error (night review 2026-12-25: the rule had no test).
        n, h = ({"given": g, "value": v, "source": "x"} for g, v in (("n", "-8"), ("h", "0.5")))
        self.refuse(n, h, {"line": "r", "formula": "n**h"}, says="broken power of a negative")

    def test_a_recheck_must_be_another_route_and_agree(self):
        base = [self.q, self.a, {"line": "P", "formula": "q*a", "unit": "lb"}]
        self.refuse(*base, {"recheck": "P", "formula": "q * a"}, says="same formula")
        self.refuse(*base, {"recheck": "P", "formula": "P*1"}, says="uses P")
        self.refuse(*base, {"recheck": "P", "formula": "2*q*a"}, says="is 100 and its recheck 200")
        self.refuse(*base, {"recheck": "P", "formula": "a*q/2 + q*a/2", "within": "0.01"}, says="needs a `because`")
        b = self.book(*base)
        self.assertEqual(b.open(), {"P": "no second route"})
        b.add({"recheck": "P", "formula": "a*q/2 + q*a/2"})
        self.assertEqual(b.open(), {})

    def test_a_line_that_rests_on_an_unchecked_line_is_open(self):
        b = self.book(self.q, self.a, {"line": "P", "formula": "q*a", "unit": "lb"},
                      {"line": "R", "formula": "2*P", "unit": "lb"}, {"recheck": "R", "formula": "P+P"})
        self.assertIn("rests on P", b.open()["R"])

    def test_roots_and_waves(self):
        b = self.book({"given": "w", "value": "30", "unit": "deg", "source": "x"},
                      {"given": "s", "value": "2", "unit": "sf", "source": "x"},
                      {"line": "h", "formula": "sin(w)"}, {"line": "r", "formula": "sqrt(s)", "unit": "ft"})
        self.assertAlmostEqual(float(b.value("h")), 0.5, places=30)
        self.assertAlmostEqual(float(b.value("r")), 2**0.5, places=14)

    def test_a_book_changed_by_hand_is_refused(self):
        path = self.dir / "b.jsonl"
        b = calc.Book(str(path))
        for e in (self.q, self.a, {"line": "P", "formula": "q*a", "unit": "lb"}):
            b.add(e)
        self.assertEqual(calc.Book(str(path)).value("P"), 100)
        path.write_text(path.read_text().replace('"shows": "100", "uses": ["a"', '"shows": "101", "uses": ["a"'))
        with self.assertRaises(calc.Refused):
            calc.Book(str(path))


# A small task of our own: post loads for three bays.
VERIFY = """import csv, pathlib, sys
rows = {r["bay"]: r for r in csv.DictReader(open(pathlib.Path(sys.argv[-1]) / "loads.csv"))}
bad = [k for k, area in {"1": 20, "2": 30, "3": 40}.items() if float(rows[k]["load_lb"]) != 100 * area]
print("wrong load in bay", *bad) if bad else None
sys.exit(bool(bad))
"""
BRIEF = """# Post loads
Give loads.csv with a row for each bay. Loads are in lb. State the governing revision in note.md.
"""


class Package(Folder):
    def setUp(self):
        super().setUp()
        self.put("in/bays.csv", "bay,area_sf\n1,20\n2,30\n3,40\n")
        self.put("in/rule_revB.md", "# Rule, revision B\n\n1.1 The load is 100 psf.\n")
        self.put("in/rule_SUPERSEDED.md", "# Rule, revision A, superseded\n\n1.1 The load is 80 psf.\n")
        self.put("brief.md", BRIEF)
        verify = self.put("work/verify.py", VERIFY)
        self.write_loads([2000, 3000, 4000])
        self.put("out/note.md", "Revision B governs; every load is the area times 100 psf.\n")
        self.contract = {
            "files": {
                "loads.csv": {"type": "csv", "columns": ["bay", "load_lb"], "key": ["bay"], "number": ["load_lb"],
                              "rows_from": {"csv": "bays.csv", "columns": ["bay"]}},
                "note.md": {"type": "text", "words": 5, "mentions": ["revision B"]}},
            "zip": "all.zip",
            "programs": [{"id": "verify", "run": [sys.executable, "-I", str(verify)]}],
            "plants": [{"breaks": "verify", "file": "loads.csv", "row": 1, "column": "load_lb", "value": "3001"}],
            "requirements": [{"id": "R1", "text": "a row for each bay", "by": ["loads.csv"]},
                             {"id": "R2", "text": "Loads are in lb.", "by": ["verify"]},
                             {"id": "R3", "text": "State the governing revision", "by": ["note.md"]}]}
        self.write_contract()
        contract.pack(self.dir / "out", self.contract)

    def write_loads(self, loads):
        self.put("out/loads.csv", "bay,load_lb\n" + "".join(f"{i},{x}\n" for i, x in enumerate(loads, 1)))

    def write_contract(self):
        self.put("work/contract.json", json.dumps(self.contract))

    def check(self):
        return contract.check(self.contract, self.dir / "out", self.dir / "in")


class Contract(Package):
    def test_the_whole_package_passes_and_every_planted_fault_is_seen(self):
        self.assertEqual(self.check(), [])
        through, tried = contract.plant(self.contract, self.dir / "out", self.dir / "in")
        self.assertEqual(through, [])
        self.assertGreaterEqual(tried, 10)

    def test_a_program_that_always_passes_is_found_out(self):
        self.contract["programs"][0]["run"] = [sys.executable, "-c", "pass"]
        through, _ = contract.plant(self.contract, self.dir / "out", self.dir / "in")
        self.assertEqual(len(through), 1)

    def test_faults_of_form(self):
        cases = {
            "wrong number": ("out/loads.csv", "bay,load_lb\n1,2000\n2,3001\n3,4000\n", "verify"),
            "missing row": ("out/loads.csv", "bay,load_lb\n1,2000\n2,3000\n", "no row for 3"),
            "a row nobody asked for": ("out/loads.csv", "bay,load_lb\n1,2000\n2,3000\n3,4000\n4,1\n", "a row for 4"),
            "a nan": ("out/loads.csv", "bay,load_lb\n1,nan\n2,3000\n3,4000\n", "'nan'"),
            "a renamed column": ("out/loads.csv", "bay,load\n1,2000\n2,3000\n3,4000\n", "no column load_lb"),
            "a placeholder": ("out/note.md", "Revision B governs. Loads TBD for now.\n", "'TBD'"),
            "a thing not said": ("out/note.md", "Every load is the area times 100.\n", "does not mention"),
        }
        for name, (path, text, says) in cases.items():
            with self.subTest(name):
                before = (self.dir / path).read_bytes()
                self.put(path, text)
                self.assertTrue(any(says in b for b in self.check()), self.check())
                self.put(path, before)
        self.assertEqual(self.check(), [])

    def test_a_requirement_nobody_checks(self):
        self.contract["requirements"].append({"id": "R4", "text": "x"})
        self.contract["requirements"].append({"id": "R5", "text": "x", "question": "is it safe?"})
        self.assertEqual(len(self.check()), 2)

    def test_the_archive_is_the_same_bytes_each_time(self):
        one = (self.dir / "out/all.zip").read_bytes()
        contract.pack(self.dir / "out", self.contract)
        self.assertEqual(one, (self.dir / "out/all.zip").read_bytes())

    def test_json_paths(self):
        self.put("out/d.json", '{"items": {"a": {"size": 1}, "b": {}}, "kind": "x"}')
        want = {"type": "json", "has": ["items/*/size"], "one_of": {"kind": ["y"]}}
        bad = contract.check_file(self.dir / "out/d.json", want, self.dir)
        self.assertEqual(bad, ["/items/b/size is missing", "/kind is 'x', not one of ['y']"])


class Kit(unittest.TestCase):
    def test_every_category_has_its_skill_and_every_skill_named_is_there(self):
        skills = {p.parent.name: p.read_text(encoding="utf-8")
                  for p in (pathlib.Path(flow.HERE).parent / "kit/skills").glob("*/SKILL.md")}
        needs = json.loads((flow.HERE / "allocations.json").read_text(encoding="utf-8"))
        for category in set(needs) - {"every"}:
            self.assertIn(f"`{category}` in `bench/allocations.json`", skills[category])
        self.assertIn("run-a-task", skills)
        for name in ("read-the-record",):
            self.assertIn(name, skills["run-a-task"])
            self.assertIn(name, skills)


class Flow(Package):
    def setUp(self):
        super().setUp()
        self.put("work/edges.json", json.dumps({
            "environmental": [{"case": "snow", "met_by": "the 100 psf", "check": "verify"}],
            "wear": "The posts are new and stand for a week.", "code": "Nothing is programmed.",
            "acts-of-god": "The brief has no such load."}))
        self.put("work/findings.json", json.dumps([
            {"id": "F1", "by": "auditor", "tried": "cold read", "case": "brief against package", "state": "holds",
             "evidence": "all three requirements found"}]))
        self.put("work/open.md", "Nothing is open.\n")
        self.rulings = {"documents": {"bays.csv": {"status": "governs", "reason": "the only list of bays"},
                                      "rule_revB.md": {"status": "governs", "reason": "the later revision"},
                                      "rule_SUPERSEDED.md": {"status": "not-in-force", "reason": "says so"}}}
        self.put("work/rulings.json", json.dumps(self.rulings))
        facts.write(facts.read(self.dir / "in"), self.dir / "work/facts.jsonl")
        book = calc.Book(str(self.dir / "work/book.jsonl"))
        for e in ({"given": "q", "value": "100", "unit": "psf", "source": self.fact("rule_revB.md", "100")},
                  {"given": "a", "value": "20", "unit": "sf", "source": self.fact("bays.csv", "20")},
                  {"line": "P", "formula": "q*a", "unit": "lb"}, {"recheck": "P", "formula": "a*q/2+a*q/2"}):
            book.add(e)
        # This machine is not the task's: the network rule is tried on its own below.
        self.assertEqual(self.run_flow("open", self.dir / "in", self.dir / "out", self.dir / "brief.md", "every",
                                       "--network-open", "a test"), 0)

    def fact(self, doc, value):
        return next(r["id"] for r in facts.load(self.dir / "work/facts.jsonl")
                    if r["kind"] == "fact" and r["doc"] == doc and r["value"] == value)

    def run_flow(self, *args):
        self.said = io.StringIO()
        with contextlib.redirect_stdout(self.said), contextlib.redirect_stderr(self.said):
            return flow.main([str(self.dir / "work"), *map(str, args)])

    def upto(self, n):
        while flow.Flow(self.dir / "work").phase() < n:
            self.assertEqual(self.run_flow("close"), 0, self.said.getvalue())

    def refused(self, says):
        self.assertEqual(self.run_flow("close"), 1)
        self.assertIn(says, self.said.getvalue())

    def test_a_sound_task_goes_through_all_eight(self):
        self.upto(8)
        self.assertEqual(self.run_flow("next"), 0)
        self.assertIn("all phases are closed", self.said.getvalue())
        self.assertEqual(len(list((self.dir / "work/checkpoints").iterdir())), 5)

    def test_smoke_wants_every_tool_of_the_category(self):
        table = json.loads((flow.HERE / "allocations.json").read_text())
        table["every"]["needs"].append({"what": "a tool nobody has", "command": "no-such-tool", "for": "x"})
        self.put("bench/allocations.json", json.dumps(table))
        here, flow.HERE = flow.HERE, self.dir / "bench"
        self.addCleanup(setattr, flow, "HERE", here)
        self.refused("a tool nobody has is missing")

    def test_smoke_refuses_an_open_network(self):
        real, flow.outside = flow.outside, lambda: "1.1.1.1:443"
        self.addCleanup(setattr, flow, "outside", real)
        f = flow.Flow(self.dir / "work")
        f.log[0]["network_open"] = ""
        self.assertTrue(any("the network is open" in b for b in flow.gate_smoke(f)))

    def test_an_input_that_changed_stops_every_close(self):
        self.upto(1)
        self.put("in/bays.csv", "bay,area_sf\n1,20\n2,30\n3,41\n")
        self.refused("an input is not what it was")

    def test_audit_faults(self):
        self.upto(1)
        cases = [
            ("work/rulings.json", {"documents": {k: v for k, v in self.rulings["documents"].items() if k != "bays.csv"}},
             "bays.csv has no ruling"),
            ("work/rulings.json", {"documents": {**self.rulings["documents"], "rule_SUPERSEDED.md":
                                                 {"status": "governs", "reason": "x"}}}, "say `although`"),
            ("work/edges.json", {"wear": "none"}, "acts-of-god has no cases"),
            ("work/contract.json", {**self.contract, "requirements": [{"id": "R9", "text": "Paint it green."}]},
             "R9: its text is in neither"),
        ]
        for path, value, says in cases:
            with self.subTest(says):
                before = (self.dir / path).read_bytes()
                self.put(path, json.dumps(value))
                self.refused(says)
                self.put(path, before)
        self.upto(2)

    def test_audit_wants_a_ruling_on_what_is_unread_and_what_disagrees(self):
        self.put("in2/a.csv", "id,days\nX,4\n")
        self.put("in2/b.csv", "id,days\nX,2\n")
        self.put("in2/s.pdf", b"%PDF")
        facts.write(facts.read(self.dir / "in2"), self.dir / "work/facts.jsonl")
        f = flow.Flow(self.dir / "work")
        f.log[0]["inputs"] = str(self.dir / "in2")
        bad = "\n".join(flow.gate_audit(f))
        self.assertIn("no ruling on a disagreement: a.csv / b.csv", bad)
        self.assertIn("unread and not settled: s.pdf", bad)

    def test_every_duty_is_ruled_on(self):
        self.put("in/rule_revB.md", "# Rule, revision B\n\n1.1 The load is 100 psf.\n\n1.2 The gap shall not exceed "
                                    "14 inches.\n\n## Hoists\n\n2.1 A hoist shall be tested.\n\n2.2 A hoist shall be tagged.\n")
        facts.write(facts.read(self.dir / "in"), self.dir / "work/facts.jsonl")
        f = flow.Flow(self.dir / "work")
        gap, tested, tagged = [r["id"] for r in facts.load(self.dir / "work/facts.jsonl") if r["kind"] == "duty"]

        def ruled(clauses):
            self.put("work/rulings.json", json.dumps({**self.rulings, "clauses": clauses}))
            return "\n".join(flow.duty_faults(f))

        self.assertIn(f"{gap} has no ruling", ruled({}))
        hoists = {"from": tested, "to": tagged, "status": "not-applicable", "reason": "no hoist", "heading": "Hoists"}
        self.assertEqual(ruled([{"id": gap, "status": "applies", "by": "verify"}, hoists]), "")
        self.assertIn("heading", ruled([{"id": gap, "status": "applies", "by": "verify"}, {**hoists, "heading": "Cranes"}]))
        self.assertIn("one at a time", ruled([{**hoists, "from": gap, "status": "applies", "by": "verify"}]))
        self.assertIn("no reason", ruled([{"id": gap, "status": "not-applicable"}, hoists]))
        self.assertIn("nobody named", ruled([{"id": gap, "status": "applies", "by": "nobody"}, hoists]))

        self.assertIn(f"{gap} applies and its 14 inches is no given", "\n".join(flow.unused_limits(f)))
        calc.Book(str(self.dir / "work/book.jsonl")).add(
            {"given": "gap", "value": "14", "unit": "in", "source": self.fact("rule_revB.md", "14")})
        self.assertEqual(flow.unused_limits(f), [])

    def test_a_duty_of_the_brief_that_no_requirement_holds(self):
        self.put("brief.md", BRIEF + "The posts must stand on plates.\n")
        self.upto(1)
        self.refused("the brief binds and no requirement holds it: The posts must stand on plates.")

    def test_a_number_read_another_way_wants_its_reading(self):
        self.put("in/gap.md", "# Gap\n\nThe gap is 91⁄2 inches wide.\n")
        facts.write(facts.read(self.dir / "in"), self.dir / "work/facts.jsonl")
        source = self.fact("gap.md", "91⁄2")
        calc.Book(str(self.dir / "work/book.jsonl")).add({"given": "gap", "value": "9.5", "unit": "in", "source": source})
        self.rulings["documents"]["gap.md"] = {"status": "governs", "reason": "x"}
        self.put("work/rulings.json", json.dumps(self.rulings))
        f = flow.Flow(self.dir / "work")
        self.assertIn("given gap is 9.5", "\n".join(flow.gate_givens(f)))
        self.put("work/rulings.json", json.dumps({**self.rulings, "readings": {source: "9 1/2"}}))
        self.assertEqual(flow.gate_givens(f), [])

    def test_a_given_from_a_superseded_document(self):
        calc.Book(str(self.dir / "work/book.jsonl")).add(
            {"given": "old", "value": "80", "unit": "psf", "source": self.fact("rule_SUPERSEDED.md", "80")})
        self.upto(2)
        self.refused("rule_SUPERSEDED.md is ruled not-in-force")

    def test_a_given_that_is_not_what_the_document_says(self):
        calc.Book(str(self.dir / "work/book.jsonl")).add(
            {"given": "b", "value": "33", "unit": "sf", "source": self.fact("bays.csv", "30")})
        self.upto(2)
        self.refused("given b is 33 and the document says 30")

    def test_plan_wants_a_planted_fault_for_every_program(self):
        self.contract["plants"] = []
        self.write_contract()
        self.upto(3)
        self.refused("program verify has no planted fault")

    def test_work_does_not_close_on_a_wrong_number(self):
        self.upto(4)
        self.write_loads([2000, 3000, 4001])
        contract.pack(self.dir / "out", self.contract)
        self.refused("wrong load in bay 3")

    def test_review_wants_second_routes_and_an_attack(self):
        self.upto(5)
        calc.Book(str(self.dir / "work/book.jsonl")).add({"line": "Q", "formula": "2*q", "unit": "psf"})
        self.refused("workbook Q: no second route")
        calc.Book(str(self.dir / "work/book.jsonl")).add({"recheck": "Q", "formula": "q+q"})
        self.put("work/findings.json", "[]")
        self.refused("holds no attack")
        self.put("work/findings.json", json.dumps([{"id": "F1", "by": "a", "tried": "corner", "case": "x",
                                                    "state": "open", "evidence": "y"}]))
        self.refused("finding F1 is open")

    def test_a_number_in_the_prose_from_memory(self):
        self.upto(5)
        self.put("out/note.md", "Revision B governs, 100 psf; the margin is 1.6, and 2,000 lb is bay 1.\n")
        contract.pack(self.dir / "out", self.contract)
        self.refused("note.md line 1: 1.6 stands in no document")
        self.assertNotIn("2,000", self.said.getvalue())

    def test_integrate_refuses_a_stale_archive_and_a_blind_program(self):
        self.upto(6)
        self.put("out/note.md", "Revision B governs, and every load is the area times 100 psf.\n")
        self.refused("stale")
        contract.pack(self.dir / "out", self.contract)
        self.put("work/verify.py", "")
        self.refused("not seen")

    def test_hand_over_wants_what_is_open_said(self):
        self.upto(7)
        (self.dir / "work/open.md").unlink()
        self.refused("open.md is not written")

    def test_a_gate_is_not_run_again_on_the_same_bytes(self):
        self.upto(4)
        self.write_loads([2000, 3000, 4001])
        self.refused("wrong load")
        self.refused("nothing has changed")

    def test_two_strikes_want_a_redesign(self):
        self.upto(4)
        for note in ("a", "b"):
            self.write_loads([2000, 3000, 4001])
            self.put("out/note.md", f"Revision B governs, and so says note {note}.\n")
            contract.pack(self.dir / "out", self.contract)
            self.refused("wrong load")
        self.write_loads([2000, 3000, 4000])
        contract.pack(self.dir / "out", self.contract)
        self.refused("two strikes")
        self.assertEqual(self.run_flow("redesign", "read the areas from the list"), 0)
        self.upto(5)

    def test_reopening_opens_every_later_phase(self):
        self.upto(6)
        self.assertEqual(self.run_flow("reopen", 2, "a given was read from the wrong row"), 0)
        self.assertEqual(flow.Flow(self.dir / "work").phase(), 2)
        self.assertEqual(self.run_flow("reopen", 5, "x"), 1)

    def test_the_log_cannot_be_edited(self):
        self.upto(2)
        path = self.dir / "work/flow.jsonl"
        path.write_text(path.read_text().replace('"phase": 1', '"phase": 6'))
        self.assertEqual(self.run_flow("next"), 1)
        self.assertIn("changed by hand", self.said.getvalue())

    def test_work_inside_the_inputs_is_refused(self):
        self.assertEqual(flow.main([str(self.dir / "in/work"), "open", str(self.dir / "in"), str(self.dir / "o"),
                                    str(self.dir / "brief.md"), "every"]), 1)


if __name__ == "__main__":
    unittest.main()
