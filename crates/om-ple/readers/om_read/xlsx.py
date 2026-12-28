"""XLSX reader. Reads the workbook XML directly so a cell's value is the exact
text stored in the file (no float round trip), its formula is kept beside it,
and a formula with no stored result is reported rather than shown as empty.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

import posixpath
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from . import tables
from .facts import Fact, Reading, Unread, revision_hints

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
_REF = re.compile(r"([A-Z]+)(\d+)")

# Built-in number formats (ECMA-376 Part 1, 18.8.30) that change how a stored
# number reads: percent and dates.
_BUILTIN_PCT = {9, 10}
_BUILTIN_DATE = set(range(14, 23)) | {45, 46, 47}


def _col(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def _text(el) -> str:
    """Text of a shared or inline string, including rich-text runs."""
    return "".join(t.text or "" for t in el.iter(f"{{{NS['m']}}}t"))


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    revision_hints(reading, path.name, "file name")
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [_text(si) for si in root.findall("m:si", NS)]
        fmt_of_style: list[str | None] = []
        if "xl/styles.xml" in names:
            st = ET.fromstring(z.read("xl/styles.xml"))
            custom = {int(f.get("numFmtId")): f.get("formatCode") for f in st.findall("m:numFmts/m:numFmt", NS)}
            for xf in st.findall("m:cellXfs/m:xf", NS):
                fid = int(xf.get("numFmtId", "0"))
                if fid in custom:
                    fmt_of_style.append(custom[fid])
                elif fid in _BUILTIN_PCT:
                    fmt_of_style.append("0%")
                elif fid in _BUILTIN_DATE:
                    fmt_of_style.append("date")
                else:
                    fmt_of_style.append(None)
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): r.get("Target") for r in rels.findall("rel:Relationship", NS)}
        for sheet in wb.findall("m:sheets/m:sheet", NS):
            name = sheet.get("name")
            state = sheet.get("state", "visible")
            rid = sheet.get(f"{{{NS['r']}}}id")
            t = target[rid]
            part = t.lstrip("/") if t.startswith("/") else posixpath.normpath(posixpath.join("xl", t))
            if state != "visible":
                reading.add(Fact("header", state, None, {"sheet": name}, f"sheet {name} is {state}"))
            _sheet(z.read(part), name, shared, fmt_of_style, reading)
        for n in names:
            if n.startswith(("xl/charts/", "xl/drawings/")) and n.endswith(".xml"):
                reading.unread.append(Unread({"part": n}, "chart or drawing part: not read"))
                break


def _sheet(xml: bytes, name: str, shared, fmts, reading: Reading) -> None:
    root = ET.fromstring(xml)
    first = len(reading.facts)
    for c in root.iter(f"{{{NS['m']}}}c"):
        ref = c.get("r")
        typ = c.get("t", "n")
        f = c.find("m:f", NS)
        v = c.find("m:v", NS)
        formula = None
        if f is not None:
            formula = "=" + (f.text or "") if f.text else f"(shared formula si={f.get('si')})"
        style = int(c.get("s", "0"))
        fmt = fmts[style] if style < len(fmts) else None
        place = {"sheet": name, "cell": ref}
        if typ == "s" and v is not None:
            value, kind = shared[int(v.text)], "text"
        elif typ == "inlineStr":
            is_ = c.find("m:is", NS)
            value, kind = (_text(is_) if is_ is not None else ""), "text"
        elif typ == "b" and v is not None:
            value, kind = ("TRUE" if v.text == "1" else "FALSE"), "cell"
        elif typ == "e" and v is not None:
            value, kind = v.text, "cell"
        elif v is not None and v.text is not None:
            value, kind = v.text, "cell"  # exact stored digits, not float()
        elif formula:
            reading.unread.append(Unread(place, f"formula {formula} has no stored result (never calculated)"))
            continue
        else:
            continue
        if kind == "text" and not value.strip():
            continue
        extra = {}
        if formula:
            extra["formula"] = formula
        if fmt:
            extra["number_format"] = fmt
        unit = None
        if fmt and "%" in fmt and kind == "cell":
            extra["note"] = "shown as a percentage: the stored value is the fraction (0.05 shows as 5%)"
        if fmt == "date":
            extra["note"] = "stored as a date serial number"
        if typ == "e":
            extra["error"] = True
        reading.add(Fact(kind, value, unit, place, value, extra=extra))
        if kind == "text":
            revision_hints(reading, value, f"{name}!{ref}")
    _surround(reading, reading.facts[first:])


def _surround(reading: Reading, cells: list[Fact]) -> None:
    """Gives each cell of a sheet its column's header, its row's label, the
    notes above its table and the unit these name."""
    at = {}
    for fact in cells:
        m = _REF.fullmatch(fact.place["cell"] or "")
        if m:
            at[int(m.group(2)), _col(m.group(1))] = fact
    if not at:
        return
    order = sorted({r for r, _ in at})
    width = max(c for _, c in at)
    # An empty row between two others stays, since it parts two tables.
    numbers = sorted(set(order) | {r - 1 for r in order if r - 1 not in order and r > order[0]})
    rows = [[at[r, c].value if (r, c) in at else "" for c in range(1, width + 1)] for r in numbers]
    said = lambda i: "; ".join(v for v in rows[i] if v)
    for head, notes, r in tables.split(rows):
        if r is None or head is None:
            continue
        header, row = rows[head], rows[r]
        ucol = tables.unit_column(header)
        first = next((c for c, v in enumerate(row) if v.strip()), 0)
        for c, text in enumerate(row):
            fact = at.get((numbers[r], c + 1))
            if fact is None:
                continue
            tables.surround(fact.place, header[c].strip(), row[first] if c > first else None,
                            "; ".join(map(said, notes)))
            if c == ucol or fact.kind != "cell":
                continue
            unit, source = tables.header_unit(header[c]), "column header"
            if not unit and ucol is not None:
                unit, source = row[ucol].strip(), "unit column"
            if not unit:
                unit, source = tables.note_unit(fact.place.get("note", ""), header[c]), "note above the table"
            if unit and "note" not in fact.extra and not fact.extra.get("error"):
                fact.unit = unit
                fact.extra["unit_source"] = source
