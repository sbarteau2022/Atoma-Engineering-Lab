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
        pages = len(pypdfium2.PdfDocument(DATA / "ufc_3_520_01.pdf"))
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
        page = pypdfium2.PdfDocument(DATA / "ufc_3_520_01.pdf")[14]
        page.render(scale=100 / 72).to_pil().save(path)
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
        price = facts(r, table=1, row=2, col=4)[0]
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
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.ifc"
            path.write_text("not a model")
            r = om_read.read(path)
        self.assertEqual(r.lines, [])
        self.assertIn("not a STEP file", r.unread[0].reason)


if __name__ == "__main__":
    unittest.main()
