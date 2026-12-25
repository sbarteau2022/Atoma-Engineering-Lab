"""Markdown and plain-text reader: each line with its line number and the
heading it sits under; pipe tables cell by cell with the column header and
row label, as the CSV reader gives them.

Provenance: written in this repository (PLE readers, 2026-12-25). The public
PLE dev task frame-extension-method ships its rules and method statements as
Markdown.
"""

from __future__ import annotations

import re
from pathlib import Path

from .csvr import REFERENCE_COLUMNS, UNIT_COLUMNS, fill_units
from .facts import QUANTITY, Fact, Reading, Unread, exact_decimal, revision_hints

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_ITEM = re.compile(r"^\s*(?:[*+-]|\d+[.)])\s")
_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    revision_hints(reading, path.name, "file name")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
        reading.unread.append(Unread({"document": True}, "not UTF-8: decoded as Windows-1252, check symbols"))
    lines = text.splitlines()
    heads: list[str] = []
    table = None  # (header cells, table number, first row line)
    tables = 0
    fenced = False
    pending: list = []
    for i, line in enumerate(lines, 1):
        if line.strip().startswith("```"):
            fenced = not fenced
            continue
        m = _HEADING.match(line) if not fenced else None
        if m:
            level = len(m.group(1))
            heads = heads[: level - 1] + [m.group(2)]
            revision_hints(reading, m.group(2), f"heading line {i}")
            table = None
        place = {"line": i}
        if heads:
            place["heading"] = " > ".join(heads)
        # A pipe table: a header line, then a rule line, then rows.
        if not fenced and "|" in line and i < len(lines) and _RULE.match(lines[i]) and table is None:
            tables += 1
            table = (_cells(line), tables)
            for c, h in enumerate(table[0], 1):
                reading.add(Fact("header", h, None, {**place, "table": tables, "row": 1, "col": c}, line))
            continue
        if table is not None:
            if _RULE.match(line):
                continue
            if "|" not in line:
                table = None
            else:
                header, t = table
                cells = _cells(line)
                ucol = next((k for k, h in enumerate(header) if h.lower() in UNIT_COLUMNS), None)
                row_unit = cells[ucol] if ucol is not None and ucol < len(cells) and cells[ucol] else None
                for c, v in enumerate(cells, 1):
                    if not v:
                        continue
                    h = header[c - 1] if c <= len(header) else ""
                    before = len(reading.facts)
                    cp = {**place, "table": t, "col": c}
                    if c <= len(header):
                        cp["column_header"] = header[c - 1]
                    if c > 1 and cells[0]:
                        cp["row_label"] = cells[0]
                    if h.lower() in REFERENCE_COLUMNS:
                        reading.add(Fact("reference", v, None, cp, v, extra={"column": h}))
                        continue
                    q = QUANTITY.fullmatch(v.replace("*", ""))
                    if q:
                        reading.add(Fact("cell", exact_decimal(q.group("num")), q.group("unit"), cp, v))
                    else:
                        reading.add(Fact("text", v, None, cp, v))
                        reading.quantities(v, cp)
                    if c - 1 != ucol:
                        fill_units(reading, before, h, row_unit)
                reading.lines.append({"place": place, "text": line})
                continue
        if line.strip():
            pending.append((i, line, place, bool(m)))
            nxt = lines[i] if i < len(lines) else ""
            # A wrapped list item or paragraph goes on in an indented line:
            # read it as one line, so "(revision C:" and its values stay together.
            if m or not (nxt.startswith((" ", "\t")) and nxt.strip() and not _ITEM.match(nxt) and not nxt.lstrip().startswith(("|", "#"))):
                first, _, fplace, is_head = pending[0]
                joined = " ".join(l.strip() if k else l for k, (_, l, _, _) in enumerate(pending))
                if len(pending) > 1:
                    fplace = {**fplace, "to_line": pending[-1][0]}
                reading.line(joined, fplace)
                if not is_head:
                    revision_hints(reading, joined, f"line {first}")
                pending = []
