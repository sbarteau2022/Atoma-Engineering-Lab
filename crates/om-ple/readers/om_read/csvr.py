"""CSV reader: every non-empty cell, with its row, column, the column's header
and the row's label (first column), as the exact text in the file.

Units: a cell's own unit text wins; else a "unit"/"units" column in the same
row; else a unit spelled as the header's suffix ("min_clearance_ft",
"staged_material_lb_per_bay"). extra.unit_source says which, so a check can
tell a printed unit from one taken from a header.

Provenance: written in this repository (PLE readers, 2026-12-25). Gaps found
on the CSVs of the public PLE dev task frame-extension-method.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .facts import QUANTITY, Fact, Reading, Unread, exact_decimal, revision_hints

# Header suffix token -> unit. Only tokens that are unambiguous as a suffix.
HEADER_UNITS = {
    "ft": "ft", "feet": "ft", "in": "in", "inch": "in", "mm": "mm", "cm": "cm", "m": "m", "km": "km",
    "sf": "sf", "sqft": "sf", "ft2": "ft2", "m2": "m2", "cy": "cy", "m3": "m3",
    "lb": "lb", "lbs": "lb", "lbf": "lbf", "kip": "kip", "kips": "kip", "kn": "kN", "n": "N", "t": "t",
    "kg": "kg", "psf": "psf", "psi": "psi", "ksi": "ksi", "ksf": "ksf", "pcf": "pcf", "plf": "plf",
    "klf": "klf", "kpa": "kPa", "mpa": "MPa", "pa": "Pa",
    "kv": "kV", "v": "V", "kva": "kVA", "mva": "MVA", "kw": "kW", "mw": "MW", "kvar": "kVAR",
    "amps": "A", "amp": "A", "ka": "kA", "hz": "Hz", "ohm": "ohm", "ohms": "ohm", "kcmil": "kcmil", "awg": "AWG",
    "days": "days", "day": "days", "hours": "h", "hrs": "h", "hr": "h", "h": "h", "min": "min",
    "mins": "min", "sec": "s", "s": "s", "weeks": "weeks", "years": "yr", "yr": "yr",
    "mph": "mph", "fps": "ft/s", "gpm": "gpm", "cfm": "cfm", "degf": "°F", "degc": "°C",
    "pct": "%", "percent": "%", "usd": "USD", "btu": "Btu", "btuh": "Btuh", "mbh": "MBH", "hp": "hp",
}
UNIT_COLUMNS = {"unit", "units", "uom"}
REFERENCE_COLUMNS = {"clause", "section", "article", "table", "ref", "reference", "code_ref"}


def header_unit(header: str) -> str | None:
    """'maximum_intended_load_lb_per_bay' -> 'lb/bay'; 'radius_ft' -> 'ft'."""
    toks = header.strip().lower().replace("-", "_").replace(" ", "_").split("_")
    if "per" in toks[1:-1]:
        i = len(toks) - 1 - toks[::-1].index("per")
        num = HEADER_UNITS.get(toks[i - 1])
        if num and i == len(toks) - 2:
            return f"{num}/{HEADER_UNITS.get(toks[-1], toks[-1])}"
    return HEADER_UNITS.get(toks[-1]) if len(toks) > 1 else None


def fill_units(reading: Reading, before: int, header: str, row_unit: str | None) -> None:
    """Gives the facts added since `before` a unit the cell does not print:
    the row's unit column, else the header's suffix."""
    fill, source = (row_unit, "unit column") if row_unit else (header_unit(header), "column header")
    if fill:
        for f in reading.facts[before:]:
            if f.kind in ("cell", "quantity", "range") and f.unit is None:
                f.unit = fill
                f.extra["unit_source"] = source


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    revision_hints(reading, path.name, "file name")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
        reading.unread.append(Unread({"document": True}, "not UTF-8: decoded as Windows-1252, check symbols"))
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(text.splitlines(), dialect))
    if not rows:
        reading.unread.append(Unread({"document": True}, "empty file"))
        return
    header = [h.strip() for h in rows[0]]
    for c, h in enumerate(header, 1):
        if h:
            reading.add(Fact("header", h, None, {"row": 1, "col": c}, rows[0][c - 1]))
    unit_col = next((i for i, h in enumerate(header) if h.lower() in UNIT_COLUMNS), None)
    for r, row in enumerate(rows[1:], 2):
        if len(row) != len(header):
            reading.unread.append(Unread({"row": r}, f"row has {len(row)} fields, header has {len(header)}"))
        label = row[0].strip() if row and row[0].strip() else None
        row_unit = row[unit_col].strip() if unit_col is not None and unit_col < len(row) else None
        for c, cell in enumerate(row, 1):
            v = cell.strip()
            if not v:
                continue
            h = header[c - 1] if c <= len(header) else ""
            place = {"row": r, "col": c}
            if h:
                place["column_header"] = h
            if label is not None and c > 1:
                place["row_label"] = label
            before = len(reading.facts)
            m = QUANTITY.fullmatch(v)
            if h.lower() in REFERENCE_COLUMNS:
                reading.add(Fact("reference", v, None, place, cell, extra={"column": h}))
                continue
            if m:
                reading.add(Fact("cell", exact_decimal(m.group("num")), m.group("unit"), place, cell,
                                 extra={"unit_source": "cell"} if m.group("unit") else {}))
            else:
                reading.add(Fact("text", v, None, place, cell))
                reading.quantities(v, place)
            # A unit the cell does not print: the row's unit column, else the header.
            if c - 1 == unit_col:
                continue
            fill_units(reading, before, h, row_unit)
