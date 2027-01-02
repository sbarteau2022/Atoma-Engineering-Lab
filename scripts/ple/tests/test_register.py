"""The advice on registers of requirements, and the library's passages.

Provenance: written in this repository (2027-01-02). The rows are made up.
"""

import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib

LAB = pathlib.Path(__file__).resolve().parents[3]
CHECK = LAB / "crates/om-ple/src/py/register.py"
LIBRARY = LAB / "crates/om-ple/library"
HEAD = "Requirement,Document,Clause,Value,Items"


def said(name, data, held=()):
    with tempfile.TemporaryDirectory() as d:
        file = pathlib.Path(d) / name
        file.write_bytes(data)
        done = subprocess.run([sys.executable, "-I", "-S", CHECK, json.dumps(held), file], capture_output=True, text=True, check=True)
    return done.stdout.splitlines()


class Register(unittest.TestCase):
    def row(self, row):
        return said("register.csv", f"{HEAD}\n{row}\n".encode())

    def test_a_row_that_can_be_looked_up_is_left_alone(self):
        for row in ("Load factor,CR-1,5.2,1.25,beams", "Torsion,CR-1,8,5 % = 0.05,walls",
                    "Strength,Maker's manual,Table 4,Table 4: 555 plf,deck", "Category,CR-1,2,III,all"):
            self.assertEqual(self.row(row), [], row)

    def test_what_another_reader_could_not_match_is_named(self):
        for row, word in (("Torsion,CR-1,8,5 %,walls", "0.05"), ("Weight,CR-1,s.6; Guide 7.1,17,walls", "more than one source"),
                          ("Strength,Maker's manual,Table 4,555 plf,deck", "table"), ("Load,CR-1,,3,walls", "give the document")):
            found = self.row(row)
            self.assertEqual(len(found), 1, row)
            self.assertIn(word, found[0])
            self.assertTrue(found[0].startswith("register.csv row 2: "))

    def test_a_constraint_on_file_that_no_row_gives_is_named(self):
        rows = f"{HEAD}\nTorsion,Criteria CR-1,8,5 % = 0.05,walls\nGap,CR-1,9,12 mm,joints\n".encode()
        held = [["H1", "a/CR-1_Criteria_Rev2.pdf", "5"], ["H2", "a/CR-1_Criteria_Rev2.pdf", "12"],
                ["H3", "a/CR-1_Criteria_Rev2.pdf", "2"], ["H4", "a/WT-7_Wind.pdf", "12"]]
        found = said("register.csv", rows, held)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].endswith(": H3, H4"), found)
        self.assertEqual(said("other.csv", b"case,value\nA,5\n", held), [])

    def test_a_workbook_in_an_archive_is_read_and_other_tables_are_not(self):
        cell = lambda ref, text: f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'
        sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1">'
                 + cell("A1", "document") + cell("B1", "clause") + cell("D1", "value") + '</row><row r="2">'
                 + cell("A2", "CR-1") + cell("B2", "8") + cell("D2", "30 %") + "</row></sheetData></worksheet>")
        book, outer = io.BytesIO(), io.BytesIO()
        with zipfile.ZipFile(book, "w") as z:
            z.writestr("xl/worksheets/sheet1.xml", sheet)
        with zipfile.ZipFile(outer, "w") as z:
            z.writestr("register.xlsx", book.getvalue())
            z.writestr("loads.csv", "case,value\nA,5 %\n")
        self.assertEqual(said("out.zip", outer.getvalue()),
                         ["register.xlsx row 2: 30 % is not also written as the fraction 0.3"])

    def test_a_broken_file_says_nothing(self):
        self.assertEqual(said("out.zip", b"PK not an archive"), [])


class Library(unittest.TestCase):
    def test_every_passage_names_a_listed_source_or_is_a_note(self):
        sources = {s["url"]: s for s in json.loads((LIBRARY / "sources.json").read_text(encoding="utf-8"))}
        rows = [json.loads(x) for x in zlib.decompress((LIBRARY / "passages.jsonl.z").read_bytes()).splitlines()]
        self.assertGreater(len(rows), 1000)
        self.assertTrue(all(len(s["sha256"]) == 64 for s in sources.values()))
        notes = [r for r in rows if r["where"] == "note"]
        self.assertEqual(len(notes), (LIBRARY / "practice.txt").read_text(encoding="utf-8").count("\n@"))
        for r in rows:
            self.assertIn(r["domain"], ("all", "civil", "structural", "electrical", "mechanical"))
            self.assertLessEqual(len(r["text"]), 2400)
            if r["where"] != "note":
                self.assertEqual(r["edition"], sources[r["url"]]["edition"])


if __name__ == "__main__":
    unittest.main()
