"""Tests of the om_read readers on real public documents (tests/data/SOURCES.txt).

Run from crates/om-ple/readers with the readers' own Python:
    python -I tests/test_om_read.py
Each test names the exact text it expects, as it stands in the source file.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE.parent))

import om_read  # noqa: E402
from om_read.facts import Reading  # noqa: E402

SHA = {
    "beam-standard-case.ifc": "856a51a9d110d9692800c1d25c374d714219ad470b67821f188c77efedbb46b6",
    "wall-with-opening-and-window.ifc": "f1cfe45b18968f2edb925549219f3d62331246c84c48770b20cfd0ce66307351",
    "ufc_3_520_01.pdf": "0a08336d7ad94cbb44de3f92f5c344b39bf588e851cbd710ce4933f06e107970",
    "eia_table.xlsx": "883fb76ceebfd370b966ce79a9c08523746245bcb8743a6edb7027845325b9fd",
    "femp_uesc_task_order.docx": "2c046c06d84a281c0cec37e56bcfe27867d820739c696ff8acbc3ba0201d21b1",
    "ezdxf_text.dxf": "303f8a23596ad94e084f6bdf2b60350a7ae32795c77c63f67945c83ae6f5d64c",
    "noaa_USW00003145_head31.csv": "a524f5960da06830ad388da76c61be174d6df2e4fc9ba1907ec624ba441890b0",
    "cpython_msg_07.eml": "8358092b45c8631df6466a2e4dc23278263b2dd2ba5765e99caba47c304dd3b5",
}


def facts(r: Reading, **where):
    return [f for f in r.facts if all(f.place.get(k) == v for k, v in where.items())]


class Data(unittest.TestCase):
    def test_files_are_the_recorded_ones(self):
        for name, sha in SHA.items():
            self.assertEqual(hashlib.sha256((DATA / name).read_bytes()).hexdigest(), sha, name)


def one_page(content: bytes) -> bytes:
    """A PDF of one Letter page that draws `content`, with Helvetica as /F1."""
    parts = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(content), content),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out, places = b"%PDF-1.4\n", []
    for number, part in enumerate(parts, 1):
        places.append(len(out))
        out += b"%d 0 obj%sendobj\n" % (number, part)
    table = b"".join(b"%010d 00000 n \n" % place for place in places)
    return (out + b"xref\n0 6\n0000000000 65535 f \n" + table
            + b"trailer<</Size 6/Root 1 0 R>>startxref\n%d\n%%%%EOF" % len(out))


class Pdf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.r = om_read.read(DATA / "ufc_3_520_01.pdf", Path(cls.tmp.name))

    def test_every_page_is_read_or_reported(self):
        import pypdfium2
        with pypdfium2.PdfDocument(DATA / "ufc_3_520_01.pdf") as doc:
            pages = len(doc)
        read = {l["place"]["page"] for l in self.r.lines}
        reported = {u.place["page"] for u in self.r.unread if "page" in u.place and "image" not in u.place}
        self.assertEqual(read | reported, set(range(1, pages + 1)))

    def test_paired_rating_keeps_both_values_and_the_line(self):
        f = [f for f in facts(self.r, page=15, line=13) if f.value == "480Y/277"]
        self.assertEqual(len(f), 1)
        self.assertEqual(f[0].unit, "V")
        self.assertEqual(f[0].extra["pair"], ["480", "277"])
        self.assertIn("480Y/277V systems for lighting", f[0].source_text)

    def test_title_from_metadata(self):
        self.assertEqual(facts(self.r, metadata="title")[0].value, "UFC 3-520-01 Interior Electrical Systems")

    def test_scanned_page_is_reported_and_rendered_never_empty(self):
        import pypdfium2
        # Page 15 as a picture: no text layer.
        path = Path(self.tmp.name) / "scan.pdf"
        with pypdfium2.PdfDocument(DATA / "ufc_3_520_01.pdf") as doc:
            doc[14].render(scale=100 / 72).to_pil().save(path)
        r = om_read.read(path, Path(self.tmp.name))
        self.assertEqual(r.lines, [])
        self.assertEqual(len(r.unread), 1)
        self.assertEqual(r.unread[0].place, {"page": 1})
        self.assertIn("no text layer", r.unread[0].reason)
        self.assertTrue(Path(r.unread[0].rendered).is_file())

    def test_the_few_words_of_a_nearly_empty_page_are_read(self):
        path = Path(self.tmp.name) / "short.pdf"
        path.write_bytes(one_page(b"BT /F1 12 Tf 72 700 Td (Q = 42 kW) Tj ET"))
        r = om_read.read(path, Path(self.tmp.name))
        self.assertEqual([(l["place"]["line"], l["text"]) for l in r.lines], [(1, "Q = 42 kW")])
        # From the top left corner of a page 792 points high.
        left, top, _, bottom = r.lines[0]["place"]["bbox"]
        self.assertTrue(70 < left < 74 and 80 < top < bottom < 96, r.lines[0]["place"])
        self.assertEqual(r.unread, [])

    def test_a_drawing_with_few_words_is_read_and_shown(self):
        path = Path(self.tmp.name) / "drawn.pdf"
        path.write_bytes(one_page(b"72 72 m 300 300 l S BT /F1 12 Tf 72 700 Td (DN 150) Tj ET"))
        r = om_read.read(path, Path(self.tmp.name))
        self.assertEqual([l["text"] for l in r.lines], ["DN 150"])
        self.assertTrue(Path(r.unread[0].rendered).is_file())


class Xlsx(unittest.TestCase):
    def test_stored_values_exactly_as_stored(self):
        r = om_read.read(DATA / "eia_table.xlsx")
        b4 = facts(r, sheet="epa_04_01", cell="B4")[0]
        self.assertEqual(b4.value, "427")
        self.assertEqual(b4.extra["number_format"], "#,###")
        self.assertEqual(facts(r, sheet="epa_04_01", cell="A4")[0].value, "2015")
        self.assertTrue(facts(r, cell="A1")[0].value.startswith("Table 4.1. Count of Electric Power"))


class Docx(unittest.TestCase):
    def test_table_cells_carry_their_column_header(self):
        r = om_read.read(DATA / "femp_uesc_task_order.docx")
        price = next(f for f in facts(r, table=1, row=2, col=4) if f.kind == "quantity")
        self.assertEqual((price.value, price.unit), ("0.00", "USD"))
        self.assertEqual(price.place["column_header"], "Price")

    def test_draft_header_is_a_revision_hint(self):
        r = om_read.read(DATA / "femp_uesc_task_order.docx")
        self.assertIn({"text": "DRAFT", "where": "section 1 header"}, r.revision_hints)
        self.assertEqual(r.to_json()["facts"][0]["revision"], "DRAFT")


class Dxf(unittest.TestCase):
    def test_text_mtext_and_block_attributes(self):
        r = om_read.read(DATA / "ezdxf_text.dxf")
        attribs = [l for l in r.lines if l["place"].get("block") == "att_block"]
        self.assertIn("VALUE-rotated", [l["text"] for l in attribs])
        self.assertIn("a word wrap example a b c d e", [l["text"] for l in r.lines])

    def test_linework_is_counted_and_rendered(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = om_read.read(DATA / "ezdxf_text.dxf", Path(tmp))
            reasons = [u.reason for u in r.unread]
            self.assertIn("47 LINE geometry entities: shapes are not read as facts", reasons)
            png = [u.rendered for u in r.unread if u.rendered]
            self.assertEqual(len(png), 1)
            self.assertTrue(Path(png[0]).is_file())


class Csv(unittest.TestCase):
    def test_cells_by_row_column_and_header(self):
        r = om_read.read(DATA / "noaa_USW00003145_head31.csv")
        self.assertEqual(facts(r, row=1, col=1)[0].value, "STATION")
        name = facts(r, row=2, column_header="NAME")[0]
        self.assertEqual(name.kind, "text")
        self.assertEqual(r.unread, [])


class Eml(unittest.TestCase):
    def test_headers_and_attachment(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = om_read.read(DATA / "cpython_msg_07.eml", Path(tmp))
            self.assertEqual(facts(r, header="Subject")[0].value, "Here is your dingus fish")
            att = [f for f in r.facts if f.kind == "attachment"][0]
            self.assertEqual((att.value, att.extra["content_type"], att.extra["bytes"]),
                             ("dingusfish.gif", "image/gif", 3512))
            self.assertTrue(Path(att.extra["saved"]).is_file())


class Numbers(unittest.TestCase):
    """Engineering forms the number rule must not split or misread."""

    def read(self, text):
        r = Reading("x", "t", "0")
        r.quantities(text, {})
        return [(f.kind, f.value, f.unit) for f in r.facts]

    def test_forms(self):
        self.assertEqual(self.read("Apply 240/120V for"), [("quantity", "240/120", "V")])
        self.assertEqual(self.read("NFPA 90A and"), [("reference", "NFPA 90A", None)])
        self.assertEqual(self.read("use 2/0 AWG at 75 °C"),
                         [("quantity", "2/0", "AWG"), ("quantity", "75", "°C")])
        self.assertEqual(self.read("13.8/4.16 kV"), [("quantity", "13.8/4.16", "kV")])
        self.assertEqual(self.read("$1,250.50"), [("quantity", "1250.50", "USD")])
        self.assertEqual(self.read("IEEE 1584-2018"), [("reference", "IEEE 1584-2018", None)])


class Cli(unittest.TestCase):
    def test_json_out_and_exit_code(self):
        out = subprocess.run([sys.executable, "-m", "om_read", str(DATA / "eia_table.xlsx"), "--no-lines"],
                             cwd=HERE.parent, capture_output=True, text=True, check=True).stdout
        d = json.loads(out)
        self.assertEqual(d["sha256"], SHA["eia_table.xlsx"])
        self.assertEqual(d["facts"][0]["id"], "F00001")

    def test_unknown_format_is_reported_not_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.step"
            p.write_text("ISO-10303-21;")
            r = om_read.read(p)
            self.assertEqual(r.unread[0].reason, "no reader for .step")


class DevTaskForms(unittest.TestCase):
    """Forms common in engineering data files, written with names and values
    of our own."""

    def test_unit_from_header_suffix(self):
        from om_read.csvr import header_unit
        self.assertEqual(header_unit("radius_ft"), "ft")
        self.assertEqual(header_unit("load_lb_per_bay"), "lb/bay")
        self.assertEqual(header_unit("voltage_band_kv"), "kV")
        self.assertIsNone(header_unit("workers_per_bay"))
        self.assertIsNone(header_unit("duty_class"))

    def test_banded_range(self):
        r = Reading("x", "t", "0")
        r.quantities("over 50 to 200", {})
        r.quantities("up to 50", {})
        self.assertEqual([(f.kind, f.value) for f in r.facts], [("range", "(50, 200]"), ("range", "(, 50]")])
        self.assertEqual((r.facts[0].extra["lower_inclusive"], r.facts[0].extra["upper_inclusive"]), (False, True))

    def test_csv_units_from_header_and_unit_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.csv"
            p.write_bytes(b"band_kv,clearance_ft\r\nover 5 to 7,3\r\n")
            r = om_read.read(p)
            rng = [f for f in r.facts if f.kind == "range"][0]
            self.assertEqual((rng.value, rng.unit, rng.extra["unit_source"]), ("(5, 7]", "kV", "column header"))
            cell = facts(r, row=2, col=2)[0]
            self.assertEqual((cell.value, cell.unit, cell.place["row_label"]), ("3", "ft", "over 5 to 7"))
            q = Path(tmp) / "p.csv"
            q.write_bytes(b"parameter,value,unit,clause\r\nbearing,1500.0,psf,4.5\r\n")
            r = om_read.read(q)
            v = facts(r, row=2, col=2)[0]
            self.assertEqual((v.value, v.unit, v.extra["unit_source"]), ("1500.0", "psf", "unit column"))
            self.assertEqual(facts(r, row=2, col=4)[0].kind, "reference")

    def test_markdown_superseded_revision_and_wrapped_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "proc.md"
            p.write_text("# PROC-01 procedure, revision A — **SUPERSEDED**\n\n"
                         "* stock: **40 feet** of face (revision B:\n  30)\n")
            d = om_read.read(p).to_json()
            self.assertEqual(d["facts"][0]["value"], "PROC-01")
            q = [f for f in d["facts"] if f["kind"] == "quantity"]
            self.assertEqual([(f["value"], f["unit"]) for f in q], [("40", "feet"), ("30", None)])
            self.assertEqual(q[1]["revision"], "revision A; SUPERSEDED")
            self.assertEqual(q[1]["extra"]["line_names_revision"], ["revision B"])
            self.assertEqual(q[1]["place"]["to_line"], 4)


class Tables(unittest.TestCase):
    """A table under its notes keeps its header, units, labels and notes. The
    files are of our own."""

    def of(self, name, data):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / name
        path.write_bytes(data) if isinstance(data, bytes) else path.write_text(data)
        return om_read.read(path)

    def cell(self, r, value, **where):
        found = [f for f in facts(r, **where) if f.value == value]
        self.assertEqual(len(found), 1, (value, where, [(f.value, f.place) for f in r.facts]))
        return found[0]

    def test_a_csv_table_below_note_lines(self):
        r = self.of("s.csv", "Pump house equipment,,,\nRev 3 - loads in service,,,\n,,,\n"
                             "Tag,Flow [gpm],Shaft power (kW),Note\nP-1,250,7.5,duty\nP-2,250,7.5,standby\n")
        flow = self.cell(r, "250", row=5)
        self.assertEqual((flow.unit, flow.extra["unit_source"]), ("gpm", "column header"))
        self.assertEqual((flow.place["column_header"], flow.place["row_label"]), ("Flow [gpm]", "P-1"))
        self.assertEqual(flow.place["note"], "Pump house equipment; Rev 3 - loads in service")
        self.assertEqual(self.cell(r, "7.5", row=6).unit, "kW")
        self.assertEqual([l["text"] for l in r.lines], ["Pump house equipment", "Rev 3 - loads in service"])
        self.assertIn("Rev 3", [h["text"] for h in r.revision_hints])
        self.assertEqual(r.unread, [])

    def test_a_note_of_two_cells_and_one_with_no_separator(self):
        r = self.of("a.csv", "Schedule,issue 7,,,\nline,wall_mm,temp_C,press_MPa,mass_kg_m3\nL-1,7.1,85,1.6,120\n")
        units = [f.unit for f in r.facts if f.kind == "cell"]
        self.assertEqual(units, ["mm", "°C", "MPa", "kg/m3"])
        r = self.of("b.csv", "# lamps, issue C\ntype,count,input_W,volts\nL1,64,38,277\n")
        self.assertEqual([f.unit for f in r.facts if f.kind == "cell"], [None, "W", "V"])

    def test_a_header_that_names_its_unit_wins_over_the_unit_column(self):
        r = self.of("bid.csv", "Item,Unit,Unit price (USD),Quantity\n12,CY,3.10,400\n")
        self.assertEqual(self.cell(r, "3.10").unit, "USD")
        self.assertEqual(self.cell(r, "400").unit, "CY")

    def test_header_units_as_people_write_them(self):
        from om_read.csvr import header_unit
        for header, unit in (("Bulk unit weight (kN/m3)", "kN/m3"), ("Live load, psf", "psf"), ("Span [ft]", "ft"),
                             ("volts", "V"), ("Limit", None), ("Unit", None), ("Head loss [ft of water]", "ft"),
                             ("Status (see note 2)", None), ("Price in USD", "USD"), ("cut in", None)):
            self.assertEqual(header_unit(header), unit, header)

    def test_a_workbook_cell_has_its_header_label_and_unit(self):
        sys.path.insert(0, str(HERE.parents[3] / "scripts/ple"))
        import traps
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "l.xlsx"
            traps.xlsx(path, {"Loads": [["Load list, issue 4", None, None], [None, None, None],
                                        ["Panel", "Demand (kW)", "Phases"], ["LP-1", 41, 3], ["LP-2", 57.5, 3]],
                              "Items": [["Item", "Weight", "Unit"], ["Skid", 14.5, "kips"]]})
            r = om_read.read(path)
        demand = self.cell(r, "57.5", sheet="Loads", cell="B5")
        self.assertEqual((demand.unit, demand.place["column_header"], demand.place["row_label"], demand.place["note"]),
                         ("kW", "Demand (kW)", "LP-2", "Load list, issue 4"))
        skid = self.cell(r, "14.5", sheet="Items")
        self.assertEqual((skid.unit, skid.extra["unit_source"], skid.place["row_label"]), ("kips", "unit column", "Skid"))

    def test_a_table_of_a_word_file_has_labels_units_and_heading(self):
        sys.path.insert(0, str(HERE.parents[3] / "scripts/ple"))
        import traps
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.docx"
            traps.docx(path, ["Basis", [["Item", "Value", "Unit"], ["Ambient", "40", "°C"]],
                              [["Run", "Length (ft)"], ["Longest", "420"]]])
            r = om_read.read(path)
        ambient = self.cell(r, "40")
        self.assertEqual((ambient.unit, ambient.place["row_label"]), ("°C", "Ambient"))
        self.assertEqual(self.cell(r, "420").unit, "ft")


class Units(unittest.TestCase):
    def test_spellings_meet_and_values_compare(self):
        from om_read.units import same, spell
        self.assertEqual(spell("minutes"), spell("min"))
        self.assertEqual(spell("kN/m³"), spell("kN/m3"))
        self.assertTrue(same("1", "ft", "12", "in") and same("0.90", None, "0.9", None))
        self.assertTrue(same("8", "ft/s", "480", "fpm") and same("10", "°C", "50", "°F"))
        self.assertFalse(same("310", "m", "310", "ft") or same("1.6", "kPa", "1.6", "MPa"))
        self.assertFalse(same("3", "ft", "3", "s"))

    def test_every_spelling_the_number_rule_knows_is_in_the_table(self):
        from om_read.facts import UNITS
        from om_read.units import spell
        for unit in UNITS:
            self.assertIsNotNone(spell(unit), unit)


class Statements(unittest.TestCase):
    """What a line states beside plain quantities."""

    def read(self, text):
        r = Reading("x", "t", "0")
        r.quantities(text, {})
        return [(f.kind, f.value, f.unit) for f in r.facts]

    def test_compound_and_hyphened_units(self):
        self.assertEqual(self.read("weighs 1.95 kN/m3 and"), [("quantity", "1.95", "kN/m3")])
        self.assertEqual(self.read("4.8 in/h over 148 acres"),
                         [("quantity", "4.8", "in/h"), ("quantity", "148", "acres")])
        self.assertEqual(self.read("the 25-year storm"), [("quantity", "25", "year")])
        self.assertEqual(self.read("a pad 10-15 ft wide"), [("quantity", "10", None), ("quantity", "15", "ft")])

    def test_tag_followed_by_an_area_is_not_a_ratio(self):
        self.assertIn(("quantity","18","m2"), self.read("Sign G-14: 18 m2"))

    def test_scoped_notes(self):
        from om_read.tables import note_unit
        self.assertEqual(note_unit("All flows CFM", "Return air"), "cfm")
        self.assertIsNone(note_unit("All flows CFM", "Pressure"))
        self.assertEqual(note_unit("Rainfall intensity in mm/h", "10-year"), "mm/h")
        self.assertIsNone(note_unit("Rainfall intensity in mm/h", "Duration"))

    def test_ratios_and_dates(self):
        self.assertEqual(self.read("limited to L/360 at 3:1"), [("ratio", "L/360", None), ("ratio", "3:1", None)])
        self.assertEqual(self.read("on 14 May 2025 or 2025-05-14 or May 14, 2025"), [("date", "2025-05-14", None)] * 3)

    def test_editions_of_codes(self):
        for text, code, edition in (("to the 2017 NEC", "NEC", "2017"), ("ASCE 7-16", "ASCE 7", "2016"),
                                    ("ASCE/SEI 7-22", "ASCE 7", "2022"), ("ASHRAE 90.1-2019", "ASHRAE 90.1", "2019"),
                                    ("NFPA 13, 2022 edition", "NFPA 13", "2022"), ("AISC 360-22", "AISC 360", "2022"),
                                    ("NFPA 70-2020", "NEC", "2020"), ("the 2021 IBC", "IBC", "2021"),
                                    ("to EN 1993-6:2007", "EN 1993-6", "2007"), ("BS EN 1991-3:2006", "EN 1991-3", "2006"),
                                    ("EN 1992-1-1:2004+A1:2014", "EN 1992-1-1", "2004+A1:2014"),
                                    ("DIN EN ISO 898-1:2013", "ISO 898-1", "2013"), ("IEC 60909-0:2016", "IEC 60909-0", "2016"),
                                    ("DIN 4085:2017-08", "DIN 4085", "2017"), ("API 650, 12th edition", "API 650", "12th"),
                                    ("API 610 11th ed.", "API 610", "11th"), ("IEEE Std 141-1993", "IEEE 141", "1993"),
                                    ("ANSI/HI 9.6.7-2015", "HI 9.6.7", "2015"), ("ANSI/ASHRAE 62.1-2022", "ASHRAE 62.1", "2022"),
                                    ("ASTM A36/A36M-19", "ASTM A36", "2019")):
            r = Reading("x", "t", "0")
            r.quantities(text, {})
            got = [(f.extra.get("code"), f.extra.get("edition")) for f in r.facts]
            self.assertEqual(got, [(code, edition)], text)


class Claims(unittest.TestCase):
    """What a brief states beside what the project's files state."""

    def survey(self, brief, **files):
        from om_read import claims
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, text in {"brief.md": brief, **{k.replace("__", "."): v for k, v in files.items()}}.items():
                paths.append(Path(tmp) / name)
                paths[-1].write_text(text)
            return claims.survey(paths[0], paths[1:])

    def test_rainfall_duration_and_anchor_embedment(self):
        result = self.survey("Rainfall is 38 mm over 6 hours. Anchors are embedded 450 mm.",
                             storms__csv="Return period (yr),6 h depth (mm)\n10,38\n",
                             bolts__csv="Group,Anchors,Embedment (mm)\nA,3,450\n")
        for quote in ["6 hours","450 mm"]:
            self.assertTrue(self.one(result,quote)["same"], quote)

    def one(self, found, quote):
        hits = [c for c in found if c["quote"] == quote]
        self.assertEqual(len(hits), 1, [c["quote"] for c in found])
        return hits[0]

    def test_a_slipped_decimal_is_shown_with_the_line_that_says_otherwise(self):
        found = self.survey("The backfill weighs 1.95 kN/m3 and the wall is 38 m long.\n",
                            soil__csv="layer,unit_weight_kN_m3\nbackfill,19.5\nclay,18\n",
                            walls__csv="wall,length_m\nW1,38\n")
        weight = self.one(found, "1.95 kN/m3")
        self.assertEqual(weight["same"], [])
        self.assertEqual([(s["value"], s["unit"], s["document"]) for s in weight["others"][:1]],
                         [("19.5", "kN/m3", "soil.csv")])
        length = self.one(found, "38 m")
        self.assertEqual([(s["value"], s["document"]) for s in length["same"]], [("38", "walls.csv")])

    def test_the_same_number_in_another_unit_is_no_agreement(self):
        found = self.survey("The route is 310 m long.\n", notes__txt="Route walked: 310 ft\n")
        route = self.one(found, "310 m")
        self.assertEqual((route["same"], route["others"][0]["unit"]), ([], "ft"))

    def test_an_edition_and_a_revision_meet_their_own_kind_only(self):
        found = self.survey("Work to the 2017 NEC from drawing E-4 revision B.\n",
                            basis__txt="The 2023 NEC is adopted. ASCE 7-22 governs loads.\n",
                            register__csv="drawing,revision,status\nE-4,B,superseded\nE-4,D,issued\n")
        code = self.one(found, "2017 NEC")
        self.assertEqual([s["value"] for s in code["others"]], ["NEC 2023"])
        rev = self.one(found, "revision B")
        self.assertEqual(rev["others"][0]["value"], "D")
        self.assertIn("superseded", rev["same"][0]["text"])

    def test_the_word_in_is_not_always_the_inch(self) -> None:
        def units(text: str) -> list:
            r = Reading("", "", "")
            r.quantities(text, {})
            return [(f.value, f.unit) for f in r.facts]

        for text, value in (("The beam is an HEB 320 in S355.", "320"), ("Use IPE 240 in grade S275", "240"),
                            ("Replace all 14 in the north bay", "14"), ("Size 6 in accordance with the schedule", "6")):
            self.assertIn((value, None), units(text), text)
        for text, value in (("a 12 in pipe", "12"), ("#5 bars at 12 in each way", "12"), ("an 8 in A53 pipe", "8"),
                            ("cover 3 in.", "3"), ("24 in", "24")):
            self.assertNotIn((value, None), units(text), text)

    def test_a_grade_stands_beside_the_grade_the_files_name(self) -> None:
        found = self.survey("Use C30/37 concrete, GL24h beams and S275 plate.\n",
                            order__txt="The slab was cast in C25/30.\nPlate delivered in S275.\n",
                            wood__csv="member,grade\nbeams,GL28h\n")
        self.assertEqual([(c["quote"], [s["value"] for s in c["same"]], [s["value"] for s in c["others"]]) for c in found],
                         [("C30/37", [], ["C25/30"]), ("GL24h", [], ["GL28h"]), ("S275", ["S275"], [])])
        # Not every letter with a number is one.
        self.assertEqual(self.survey("Look at S101 and C12 in the set.\n", a__txt="S102\n"), [])

    def test_a_number_without_a_unit_does_not_crowd_out_those_with_one(self) -> None:
        rows = "".join(f"E{i},{i * 90},0.85\n" for i in range(1, 6))
        found = self.survey("The essential load is 212 kW at a power factor of 0.85.\n",
                            loads__csv=f"panel,load kW,power factor\n{rows}Total,221,0.85\n")
        others = self.one(found, "212 kW")["others"]
        # The nearest first, among those that fit as well.
        self.assertEqual((others[0]["value"], {s["unit"] for s in others}), ("221", {"kW"}))

    def test_the_nearest_is_found_across_units(self) -> None:
        found = self.survey("The rising main is 2.35 km long.\n",
                            s__csv="point,chainage (m),level (m)\nPump,0,112.4\nV1,1210,131.0\nV2,1900,140.5\nInlet,2530,159.4\n")
        self.assertEqual(self.one(found, "2.35 km")["others"][0]["value"], "2530")
        # Where the files name no unit, by the number alone.
        found = self.survey("The rainfall intensity is 4.8 in/h.\n",
                            r__csv="storm,rainfall intensity\nA,3.0\nB,5.4\nC,9.1\n")
        self.assertEqual(self.one(found, "4.8 in/h")["others"][0]["value"], "5.4")

    def test_a_bolt_in_the_sentence_does_not_let_another_item_in(self) -> None:
        found = self.survey("Check gantry G-14. Each leg stands on six M30 anchors. The plate is 40 mm thick.\n",
                            g__csv="gantry,anchors,size,plate thickness (mm)\nG-12,6,M30,40\nG-14,8,M24,45\n")
        self.assertEqual([(c["quote"], [s["value"] for s in c["same"]], [s["value"] for s in c["others"]]) for c in found],
                         [("six M30 anchors", [], ["8"]), ("M30", [], ["M24"]), ("40 mm", [], ["45"])])

    def test_a_count_in_words_is_a_count(self) -> None:
        found = self.survey("Each leg stands on six anchors.\n", legs__csv="leg,anchors\nG,8\n")
        self.assertEqual([(c["quote"], c["value"], [s["value"] for s in c["others"]]) for c in found],
                         [("six anchors", "6", ["8"])])
        # Only where the files count the same thing: else it is part of the order.
        self.assertEqual(self.survey("Write the mass of two beams in three parts.\n",
                                     loads__csv="name,kg\nbeam,9.8\ncolumn,12\n"), [])

    def test_a_space_between_thousands_is_read_both_ways(self) -> None:
        found = self.survey("The bridge spans 14.2 m.\n", notes__txt="Span between bearings 14 200 mm.\n")
        self.assertEqual([(s["value"], s["unit"]) for s in self.one(found, "14.2 m")["same"]], [("14200", "mm")])
        r = Reading("", "", "")
        r.quantities("B1 12 450 kN, 3 450 and 1 200 000 N", {})
        got = [(f.value, f.unit) for f in r.facts]
        for part in (("450", "kN"), ("12450", "kN"), ("1200000", "N")):
            self.assertIn(part, got)
        self.assertNotIn(("3450", None), got)

    def test_a_note_above_a_table_names_the_unit_of_its_columns(self) -> None:
        def units(note: str) -> list:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "loads.csv"
                path.write_text(f"Clinic - loads\n{note}\npanel,load,power factor,length_m\nE1,96,0.85,3\nE2,74,0.85,4\n")
                return [f.unit for f in om_read.read(path).facts if f.kind == "cell"][:3]

        for note, wanted in (("Loads in kW", ["kW", None, "m"]), ("All loads are in kW.", ["kW", None, "m"]),
                             ("Levels in m", [None, None, "m"]), ("Loads in the north wing", [None, None, "m"])):
            self.assertEqual(units(note), wanted, note)

    def test_an_older_eurocode_stands_beside_the_one_the_project_uses(self):
        found = self.survey("Work to EN 1992-1-1:2004 and to API 650, 11th edition.\n",
                            basis__txt="Concrete: BS EN 1992-1-1:2023. Tanks: API 650, 13th edition.\n")
        self.assertEqual([(c["quote"], [s["value"] for s in c["others"]]) for c in found],
                         [("EN 1992-1-1:2004", ["EN 1992-1-1 2023"]), ("API 650, 11th edition", ["API 650 13th"])])

    def test_what_only_the_brief_states_and_what_is_an_order(self):
        found = self.survey("Use a factor of safety of 1.5. Hand in `a_2.csv` with 3 decimals.\n",
                            notes__txt="The gate is green.\n")
        self.assertEqual([(c["quote"], c["same"], c["others"]) for c in found], [("1.5", [], [])])

    def test_a_unit_with_a_note_behind_it_and_units_of_heat_transfer(self):
        found = self.survey("The site has 14.6 acres. The motor draws 650 % at start. Fouling is 0.0035 m2K/W.\n",
                            a__csv="site,Area (ac)\nall,16.4\n", b__csv="what,value,unit\nstart current,560,% FLA\n",
                            c__md="Fouling resistance 0.00035 m²K/W\n")
        self.assertEqual([(c["quote"], c["others"][0]["value"], c["others"][0]["unit"]) for c in found],
                         [("14.6 acres", "16.4", "ac"), ("650 %", "560", "%"), ("0.0035 m2K/W", "0.00035", "m²K/W")])

    def test_values_no_word_ties_to_a_claim_are_given_as_such(self):
        found = self.survey("Pipe supports stand at 6.5 m.\n", rack__txt="Bent spacing 5.6 m typical\nMargin 12 kPa\n")
        others = self.one(found, "6.5 m")["others"]
        self.assertEqual([(s["value"], s["unit"], s["loose"]) for s in others], [("5.6", "m", True)])

    def test_a_number_inside_a_designation_is_no_claim(self):
        found = self.survey("Check line 6-CW-118 of 40 m.\n", list__csv="line,length_m\n6-CW-118,40\n")
        self.assertEqual([c["quote"] for c in found], ["40 m"])

    def test_the_row_a_survey_shows_is_one_of_the_reading_s_rows(self):
        # Who checks a quote looks it up in the rows: both must be the same.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "beams.csv"
            path.write_text("Beam list, issue 2\ndrawing,title,span (m)\nK-12,Framing K-12,18\nK-13,Stair,6\n")
            brief = Path(d) / "brief.md"
            brief.write_text("The framing on K-12 has a span of 17 m.")
            from om_read import claims
            rows = om_read.read(path).to_json()["rows"]
            self.assertIn({"text": "K-12 | Framing K-12 | 18",
                           "shown": "drawing=K-12 | title=Framing K-12 | span (m)=18"
                                    "  (above the table: Beam list; issue 2)"}, rows)
            self.assertIn("drawing | title | span (m)", [r["text"] for r in rows])
            found = [s["text"] for c in claims.survey(brief, [path]) for s in c["others"] + c["same"]]
            self.assertTrue(found)
            for text in found:
                self.assertIn(text, [r["shown"] for r in rows])

    def test_the_command_line_gives_the_survey_as_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            brief, notes = Path(tmp) / "brief.md", Path(tmp) / "notes.txt"
            brief.write_text("The tank is 18 m high.\n")
            notes.write_text("Tank height 16 m\n")
            done = subprocess.run([sys.executable, "-m", "om_read", str(brief), "--against", str(notes)],
                                  cwd=Path(om_read.__file__).parents[1], capture_output=True, text=True, check=True)
        out = json.loads(done.stdout)
        self.assertEqual([(c["quote"], c["others"][0]["value"]) for c in out["claims"]], [("18 m", "16")])


class Ifc(unittest.TestCase):
    def line(self, r, name):
        found = [l for l in r.lines if f'name="{name}"' in l["text"]]
        self.assertEqual(len(found), 1, name)
        return found[0]

    def test_an_element_carries_its_place_shape_material_and_properties(self):
        r = om_read.read(DATA / "wall-with-opening-and-window.ifc")
        wall = self.line(r, "Wall for Test Example")
        self.assertEqual(wall["place"], {"id": "#45", "entity": "IFCWALLSTANDARDCASE"})
        for part in (
            'in "Default Building Storey"',
            "at (0, 0, 0)",
            "extruded 2000 from (0, 0, 0) to (0, 0, 2000)",
            "profile outline (0, 0) (0, 300) (3000, 300) (3000, 0) (0, 0)",
            "material Name of the material used for the wall 300.",
            "Pset_WallCommon.ThermalTransmittance=2.4E-1",
            "Pset_WallCommon.IsExternal=T",
        ):
            self.assertIn(part, wall["text"])
        # Placed relative to the opening, which is placed relative to the wall.
        self.assertIn("at (1000, 50, 500)", self.line(r, "Window for Test Example")["text"])
        self.assertIn("in the opening #80 of #45", self.line(r, "Window for Test Example")["text"])

    def test_units_storeys_and_counts_come_first(self):
        r = om_read.read(DATA / "wall-with-opening-and-window.ifc")
        text = [l["text"] for l in r.lines]
        self.assertTrue(text[0].startswith("schema IFC4"))
        self.assertIn("LENGTHUNIT MILLI METRE", text[1])
        self.assertIn("PLANEANGLEUNIT DEGREE", text[1])
        self.assertTrue(any('IFCBUILDINGSTOREY "Default Building Storey"' in t and "elevation 0." in t for t in text))
        self.assertIn("1 IFCWINDOW", " ".join(text[:8]))

    def test_a_section_and_the_ends_of_a_beam(self):
        r = om_read.read(DATA / "beam-standard-case.ifc")
        beam = self.line(r, "A-1")["text"]
        self.assertIn("IFCISHAPEPROFILEDEF IPE220 110. 220. 5.9 9.2 12.0", beam)
        self.assertIn("extruded 2000 from (0, -55, 110) to (2000, -55, 110)", beam)

    def test_text_is_decoded(self):
        from om_read.ifc import decode
        self.assertEqual(decode("Tr\\X2\\00E4\\X0\\ger 30\\X\\B0 O''Neil \\S\\d"), "Tr\u00e4ger 30\u00b0 O'Neil \u00e4")

    def test_a_file_that_is_not_step_is_reported(self):
        r = self.written("not a model")
        self.assertEqual(r.lines, [])
        self.assertIn("not a STEP file", r.unread[0].reason)
        self.assertIn("not a STEP file", r.broken)

    def written(self, text: str) -> Reading:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.ifc"
            path.write_text(text)
            return om_read.read(path)

    # A model of this repository's own making: a yard with one shed in it.
    SHED = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');
FILE_NAME('shed.ifc','2026-12-28T00:00:00',('om'),('om'),'om','om','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('0000000000000000000001',$,'Shed',$,$,$,$,(#10),#2);
#2=IFCUNITASSIGNMENT((#3));
#3=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#4=IFCSITE('0000000000000000000002',$,'Yard',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);
#5=IFCBUILDING('0000000000000000000003',$,'Shed',$,$,$,$,$,.ELEMENT.,$,$,$);
#6=IFCRELAGGREGATES('0000000000000000000004',$,$,$,#1,(#4));
#7=IFCRELAGGREGATES('0000000000000000000005',$,$,$,#4,(#5));
#10=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#11,$);
#11=IFCAXIS2PLACEMENT3D(#12,$,$);
#12=IFCCARTESIANPOINT((0.,0.,0.));
ENDSEC;
END-ISO-10303-21;
"""

    def test_a_sound_model_is_not_called_broken(self):
        r = self.written(self.SHED)
        self.assertIsNone(r.broken)
        self.assertEqual(r.unread, [])
        self.assertIn("LENGTHUNIT METRE", r.lines[1]["text"])
        for name in ("wall-with-opening-and-window.ifc", "beam-standard-case.ifc"):
            self.assertIsNone(om_read.read(DATA / name).broken, name)
        self.assertIsNone(json.loads(om_read.facts.dumps(r))["broken"])

    def test_one_reference_where_a_list_belongs_is_named(self):
        r = self.written(self.SHED.replace("#4,(#5));", "#4,#5);"))
        self.assertEqual(
            r.broken,
            "malformed: #7 IFCRELAGGREGATES: attribute 6 must be a list in brackets, and #5 stands there",
        )
        self.assertEqual(r.unread[-1].place, {"document": True})
        self.assertEqual(json.loads(om_read.facts.dumps(r))["broken"], r.broken)

    def test_a_list_where_one_reference_belongs_is_named(self):
        r = self.written(self.SHED.replace("(#10),#2);", "(#10),(#3));"))
        self.assertEqual(
            r.broken,
            "malformed: #1 IFCPROJECT: attribute 9 must be one reference, and a list stands there",
        )


class Broken(unittest.TestCase):
    """A reading says so when its reader could not open the file at all."""

    def failing(self, error: Exception) -> Reading:
        """A reading of a sound model by a reader that raises `error`."""
        import om_read.ifc
        real = om_read.ifc.read

        def fails(path, reading, render_dir):
            raise error

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.ifc"
            path.write_text(Ifc.SHED)
            om_read.ifc.read = fails
            try:
                return om_read.read(path)
            finally:
                om_read.ifc.read = real

    def test_a_reader_that_fails_says_the_file_is_broken(self):
        r = self.failing(KeyError("x"))
        self.assertEqual(r.broken, "reader failed: KeyError: 'x'")
        self.assertEqual([(u.place, u.reason) for u in r.unread], [({"document": True}, r.broken)])

    def test_what_is_only_left_out_does_not_break_a_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            path.write_bytes(b"\x89PNG")
            r = om_read.read(path)
        self.assertIn("no reader for", r.unread[0].reason)
        self.assertIsNone(r.broken)

    def test_a_reader_whose_library_is_missing_is_not_a_broken_file(self):
        with self.assertRaises(ModuleNotFoundError):
            self.failing(ModuleNotFoundError("No module named 'ezdxf'"))


class Zip(unittest.TestCase):
    """An archive is read as the files it holds, and is broken when one of
    them cannot be used."""

    def pack(self, tmp: str, files: dict[str, bytes]) -> Path:
        import zipfile
        path = Path(tmp) / "pack.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in files.items():
                z.writestr(name, data)
        return path

    def test_every_file_is_named_and_a_sound_archive_stands(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = om_read.read(self.pack(tmp, {
                "out/loads.csv": b"member,kN\nB1,12.5\n", "out/result.json": b'{"a": 1}',
                "out/notes.md": b"# Notes\n", "out/empty.csv": b"", "out/shape.step": b"x"}))
        self.assertIsNone(r.broken)
        self.assertEqual([l["place"]["member"] for l in r.lines],
                         ["out/loads.csv", "out/result.json", "out/notes.md", "out/empty.csv", "out/shape.step"])
        self.assertEqual(r.lines[0]["text"], "18 bytes")

    def test_a_file_in_it_that_cannot_be_used_breaks_the_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = om_read.read(self.pack(tmp, {"a.json": b"{", "b.ifc": b"not a model", "c.csv": b"x,y\n1,2\n"}))
        self.assertTrue(r.broken.startswith("malformed: 2 of its 3 files cannot be used: a.json: it is not JSON"), r.broken)
        self.assertIn("b.ifc: not a STEP file", r.broken)
        self.assertEqual(len(r.lines), 3)

    def test_an_empty_file_in_it_is_read_as_one_handed_in_alone_would_be(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = om_read.read(self.pack(tmp, {"out/empty.csv": b"", "out/yard.ifc": b""}))
        self.assertEqual(r.broken, "malformed: 1 of its 2 files cannot be used: out/yard.ifc: not a STEP file: no ISO-10303-21 at its start")

    def test_an_archive_with_no_file_is_broken(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pack.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("out/", b"")
            self.assertEqual(om_read.read(path).broken, "malformed: the archive holds no file")

    def test_an_encrypted_file_in_it_breaks_the_reading(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pack.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("out/loads.csv", b"x\n1\n")
                z.writestr("out/notes.md", b"# Notes\n")
            # zipfile writes no encrypted file: mark the first one so in the central directory.
            data = bytearray(path.read_bytes())
            data[data.index(b"PK\x01\x02") + 8] |= 0x1
            path.write_bytes(bytes(data))
            r = om_read.read(path)
        self.assertEqual(r.broken, "malformed: 1 of its 2 files cannot be used: out/loads.csv: it is encrypted")

    def test_past_the_size_limit_a_file_is_listed_as_not_taken_out(self):
        import om_read.zip as zip_reader
        real = zip_reader.MOST_BYTES
        zip_reader.MOST_BYTES = 4  # a.csv is 4 bytes, b.json 1 more
        try:
            with tempfile.TemporaryDirectory() as tmp:
                r = om_read.read(self.pack(tmp, {"a.csv": b"x\n1\n", "b.json": b"{"}))
        finally:
            zip_reader.MOST_BYTES = real
        self.assertIsNone(r.broken)
        self.assertEqual([(u.place, u.reason) for u in r.unread],
                         [({"member": "b.json"}, "not taken out: the archive holds more than 512 MiB")])

    def test_what_is_no_archive_is_broken(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.zip"
            path.write_bytes(b"PK\x03\x04 cut short")
            self.assertIn("not a ZIP archive", om_read.read(path).broken)
            sound = self.pack(tmp, {"a.csv": b"x\n1\n"})
            data = bytearray(sound.read_bytes())
            data[35] ^= 0xFF  # one byte of the packed table
            sound.write_bytes(bytes(data))
            self.assertIn("a.csv: it cannot be taken out", om_read.read(sound).broken)

    def test_a_reader_whose_library_is_missing_says_nothing_of_the_file(self):
        import om_read.ifc
        real = om_read.ifc.read

        def fails(path, reading, render_dir):
            raise ModuleNotFoundError("No module named 'ezdxf'")

        om_read.ifc.read = fails
        try:
            with tempfile.TemporaryDirectory() as tmp:
                r = om_read.read(self.pack(tmp, {"yard.ifc": b"x"}))
        finally:
            om_read.ifc.read = real
        self.assertIsNone(r.broken)
        self.assertEqual([(u.place, u.reason) for u in r.unread],
                         [({"member": "yard.ifc"}, "not opened: No module named 'ezdxf'")])


class Fcstd(unittest.TestCase):
    """The small part of FreeCAD's own form that the reader rests on."""

    XML = """<?xml version='1.0' encoding='utf-8'?>
<Document SchemaVersion="4"><Properties Count="1"><Property name="Comment" type="App::PropertyString">
<String value="plate, rev B"/></Property></Properties>
<Objects Count="2"><Object type="Sketcher::SketchObject" name="Sketch"/><Object type="PartDesign::Pad" name="Pad"/></Objects>
<ObjectData Count="2"><Object name="Sketch"><Properties Count="1">
<Property name="Constraints" type="Sketcher::PropertyConstraintList"><ConstraintList count="3">
<Constrain Name="width" Type="7" Value="60.0000000000000000" IsDriving="1"/><Constrain Name="" Type="1" Value="0"/>
<Constrain Name="" Type="11" Value="4.5000" IsDriving="0"/></ConstraintList></Property></Properties></Object>
<Object name="Pad"><Properties Count="4"><Property name="Label" type="App::PropertyString"><String value="Plate"/></Property>
<Property name="Length" type="App::PropertyLength"><Float value="10.0000000000000000"/></Property>
<Property name="Placement" type="App::PropertyPlacement"><PropertyPlacement Px="5.0" Py="0.0" Pz="0.0" Q0="0" Q1="0" Q2="0" Q3="1"/></Property>
<Property name="Shape" type="Part::PropertyPartShape"><Part file="PartShape.brp"/></Property></Properties></Object></ObjectData></Document>"""
    SHAPE = "DBRep_DrawableShape\n\nLocations 0\nTShapes 2\nVe\n1e-07\n0 0 0\n0 0\n\nVe\n1e-07\n60 40 10\n0 0\n\n"

    def read(self, files: dict[str, str]):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plate.FCStd"
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            return om_read.read(path)

    def test_dimensions_constraints_and_extent(self):
        r = self.read({"Document.xml": self.XML, "PartShape.brp": self.SHAPE})
        self.assertIsNone(r.broken)
        said = [l["text"] for l in r.lines]
        for line in ("Comment: plate, rev B", "width: distance in x 60 mm", "radius 4.5 mm (follows from the others)",
                     "Plate (PartDesign::Pad)", "Length: 10 mm", "Placement: at (5, 0, 0) mm",
                     "vertices reach x 0 to 60 mm; y 0 to 40 mm; z 0 to 10 mm"):
            self.assertIn(line, said)

    def test_parts_with_places_of_their_own_are_not_measured(self):
        r = self.read({"Document.xml": self.XML, "PartShape.brp": self.SHAPE.replace("Locations 0", "Locations 1")})
        self.assertIsNone(r.broken)
        self.assertIn("places of their own", r.unread[0].reason)

    def test_a_shape_that_is_gone_or_no_document_is_broken(self):
        self.assertIn("is not in the file", self.read({"Document.xml": self.XML}).broken)
        self.assertIn("no Document.xml", self.read({"a.txt": "x"}).broken)
        self.assertIn("cut short", self.read({"Document.xml": self.XML[:300]}).broken)


class Pptx(unittest.TestCase):
    """Slides in the order shown, with a table's headings and the notes."""

    P = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
    A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    KIND = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"

    def parts(self) -> dict[str, str]:
        rel = lambda *r: "<Relationships>" + "".join(
            f'<Relationship Id="{i}" Type="{self.KIND}{k}" Target="{t}"/>' for i, k, t in r) + "</Relationships>"
        text = lambda words, kind="": (f'<p:sp><p:nvSpPr><p:nvPr>{kind}</p:nvPr></p:nvSpPr><p:txBody><a:p><a:r><a:t>'
                                       f'{words}</a:t></a:r></a:p></p:txBody></p:sp>')
        row = lambda *cells: "<a:tr>" + "".join(
            f"<a:tc><a:txBody><a:p><a:r><a:t>{c}</a:t></a:r></a:p></a:txBody></a:tc>" for c in cells) + "</a:tr>"
        slide = lambda body: f"<p:sld {self.P} {self.A}><p:cSld><p:spTree>{body}</p:spTree></p:cSld></p:sld>"
        return {
            "ppt/presentation.xml": f'<p:presentation {self.P} {self.R}><p:sldIdLst><p:sldId id="1" r:id="r2"/>'
                                    '<p:sldId id="2" r:id="r1"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": rel(("r1", "slide", "slides/slide1.xml"), ("r2", "slide", "slides/slide2.xml")),
            "ppt/slides/slide1.xml": slide(text("Second shown")),
            "ppt/slides/slide2.xml": slide(text("Loads", '<p:ph type="title"/>') + "<p:graphicFrame><a:tbl>"
                                           + row("member", "load (kN)") + row("B1", "12.5") + "</a:tbl></p:graphicFrame>"),
            "ppt/slides/_rels/slide2.xml.rels": rel(("n", "notesSlide", "../notesSlides/n1.xml"), ("i", "image", "../media/a.png")),
            "ppt/notesSlides/n1.xml": f"<p:notes {self.P} {self.A}>{text('Check B1')}</p:notes>",
        }

    def read(self, files: dict[str, str]):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "deck.pptx"
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            return om_read.read(path)

    def test_slides_tables_and_notes(self):
        r = self.read(self.parts())
        self.assertIsNone(r.broken)
        self.assertEqual([(l["place"]["slide"], l["text"]) for l in r.lines],
                         [(1, "Loads"), (1, "member"), (1, "load (kN)"), (1, "B1"), (1, "12.5"), (1, "Check B1"), (2, "Second shown")])
        load = next(f for f in r.facts if f.value == "12.5")
        self.assertEqual((load.unit, load.place["column_header"], load.place["row_label"]), ("kN", "load (kN)", "B1"))
        self.assertEqual([u.reason for u in r.unread], ["image not read: a.png"])

    def test_a_slide_that_is_gone_breaks_it(self):
        parts = self.parts()
        del parts["ppt/slides/slide1.xml"]
        self.assertIn("ppt/slides/slide1.xml is missing", self.read(parts).broken)


class Values(unittest.TestCase):
    """What two answers are set side by side by."""

    def of(self, name: str, text: str) -> dict:
        from om_read.values import of
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_text(text)
            return of(path)

    def test_a_table_names_its_values_by_row_and_column(self):
        a = self.of("a.csv", 'member,load kN,note\nB1,12.50,ok\nB2,"1,200",200 mm wide\nB2,7,x\n')
        self.assertEqual(a, {"B1.load kN": "12.50", "B1.note": "ok", "B2.load kN": "1200", "B2.note": "200 mm wide",
                             "B2.load kN #2": "7", "B2.note #2": "x"})
        b = self.of("a.csv", 'member,note,load kN\nB1,ok,12.50\nB2,200 mm wide,"1,200"\nB2,x,7\n')
        self.assertEqual(a, b)

    def test_names_beside_values_without_a_heading(self):
        self.assertEqual(self.of("s.csv", "Total thrust,98.34\nPeak time,124.7\nGrade,S275\n"),
                         {"Total thrust": "98.34", "Peak time": "124.7", "Grade": "S275"})

    def test_a_json_file_keeps_its_digits(self):
        self.assertEqual(self.of("a.json", '{"T": 1.0500, "m": [{"id": "B", "kN": 4e3}], "ok": true, "z": null}'),
                         {"T": "1.0500", "m[B].id": "B", "m[B].kN": "4e3", "ok": "true", "z": "null"})


class DeliveryDocuments(unittest.TestCase):
    def test_prose_trace_and_member_readback_are_separate_from_blind_comparison(self):
        import zipfile
        import docx
        from om_read.values import of, excerpt, Malformed
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pdf = root / "design.pdf"
            pdf.write_bytes(one_page(b"BT /F1 12 Tf 24 600 Td (Rated 450 A) Tj ET"))
            memo = root / "memo.docx"
            document = docx.Document()
            document.add_paragraph("Net load 355.50 kW")
            document.save(memo)
            self.assertIn("450 A", of(pdf, trace=True).values())
            self.assertIn("355.50 kW", of(memo, trace=True).values())
            archive = root / "package.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.write(memo, "result/memo.docx")
                z.write(pdf, "design.pdf")
                z.writestr("sheet.csv", "member,load kN,note\nB1,12.50,ok\n")
            self.assertEqual(len(of(archive)), 2)
            traced = of(archive, trace=True)
            self.assertIn("355.50 kW", traced.values())
            self.assertIn("450 A", traced.values())
            self.assertIn("Net load 355.50 kW", excerpt(archive, "result/memo.docx"))
            with self.assertRaises(Malformed):
                excerpt(archive, "memo.docx")


if __name__ == "__main__":
    unittest.main()
