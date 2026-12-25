"""CSV reader: every non-empty cell, with its row, column and the column's
header, as the exact text in the file.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

import csv
from pathlib import Path

from .facts import QUANTITY, Fact, Reading, Unread, exact_decimal, revision_hints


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
    header = rows[0]
    for c, h in enumerate(header, 1):
        if h.strip():
            reading.add(Fact("header", h.strip(), None, {"row": 1, "col": c}, h))
    for r, row in enumerate(rows[1:], 2):
        if len(row) != len(header):
            reading.unread.append(Unread({"row": r}, f"row has {len(row)} fields, header has {len(header)}"))
        for c, cell in enumerate(row, 1):
            v = cell.strip()
            if not v:
                continue
            place = {"row": r, "col": c}
            if c <= len(header) and header[c - 1].strip():
                place["column_header"] = header[c - 1].strip()
            m = QUANTITY.fullmatch(v)
            if m:
                reading.add(Fact("cell", exact_decimal(m.group("num")), m.group("unit"), place, cell))
            else:
                reading.add(Fact("text", v, None, place, cell))
