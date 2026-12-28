"""CSV reader: every non-empty cell, with its row, column, the column's header
and the row's label (first column), as the exact text in the file. The rows
above a table (its title, "all levels in m") are read as lines, and go with
the place of each cell below them.

Units: a cell's own unit text wins; else the one its header names ("Span
[ft]", "span_ft", "load_lb_per_bay"); else a "unit" column in the same row.
extra.unit_source says which, so a check can tell a printed unit from one
taken from a header.

Provenance: written in this repository (PLE readers, 2026-12-25; the table's
shape, packet GIVENS-1, 2026-12-28).
"""

from __future__ import annotations

import csv
from pathlib import Path

from . import tables
from .facts import Fact, Reading, Unread, revision_hints
from .tables import header_unit  # noqa: F401  (its first home)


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
    # From the lines as they are, so a cell may hold a line break.
    rows = list(csv.reader(text.splitlines(keepends=True), dialect))
    if not rows:
        reading.unread.append(Unread({"document": True}, "empty file"))
        return
    said = lambda i: "; ".join(c.strip() for c in rows[i] if c.strip())
    header: list[str] = []
    for head, notes, r in tables.split(rows):
        if r is None:
            header = [h.strip() for h in rows[head]]
            for c, h in enumerate(header, 1):
                if h:
                    reading.add(Fact("header", h, None, {"row": head + 1, "col": c}, rows[head][c - 1]))
            continue
        if head is None:
            reading.line(said(r), {"row": r + 1})
            revision_hints(reading, said(r), f"row {r + 1}")
            continue
        row = rows[r]
        if len(row) != len(rows[head]):
            reading.unread.append(Unread({"row": r + 1}, f"row has {len(row)} fields, header has {len(rows[head])}"))
        unit_col = tables.unit_column(header)
        row_unit = row[unit_col].strip() if unit_col is not None and unit_col < len(row) else None
        label = row[0].strip() if row else ""
        for c, text in enumerate(row):
            if not text.strip():
                continue
            h = header[c] if c < len(header) else ""
            place = tables.surround({"row": r + 1, "col": c + 1}, h, label if c else None,
                                    "; ".join(map(said, notes)))
            tables.cell(reading, text, place, h, row_unit, c == unit_col)
