"""DOCX reader: body paragraphs and table cells in document order, with
paragraph and table positions; headers and footers (title blocks, revision
lines) too. Uses python-docx.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from . import tables
from .facts import Reading, Unread, revision_hints


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    revision_hints(reading, path.name, "file name")
    d = docx.Document(str(path))
    for i, section in enumerate(d.sections, 1):
        for where, part in (("header", section.header), ("footer", section.footer)):
            if part.is_linked_to_previous and i > 1:
                continue
            for j, p in enumerate(part.paragraphs, 1):
                if p.text.strip():
                    reading.line(p.text, {"section": i, where: j})
                    revision_hints(reading, p.text, f"section {i} {where}")
    para_no = table_no = 0
    heading = ""
    for block in d.iter_inner_content():
        if isinstance(block, Paragraph):
            para_no += 1
            if block.text.strip():
                place = {"paragraph": para_no}
                if block.style is not None and block.style.name:
                    place["style"] = block.style.name
                    if block.style.name.startswith(("Heading", "Title")):
                        heading = block.text.strip()
                if heading and heading != block.text.strip():
                    place["heading"] = heading
                reading.line(block.text, place)
                if para_no <= 40:
                    revision_hints(reading, block.text, f"paragraph {para_no}")
        elif isinstance(block, Table):
            table_no += 1
            _table(block, table_no, heading, reading)
    pics = [r for r in d.part.rels.values() if "image" in r.reltype]
    if pics:
        reading.unread.append(Unread({"images": len(pics)}, "embedded images: content not read as text"))
    if d.part.package is not None:
        for rel in d.part.rels.values():
            if "comments" in rel.reltype:
                reading.unread.append(Unread({"part": "comments"}, "review comments present: not read"))
                break


def _table(t: Table, n: int, heading: str, reading: Reading) -> None:
    rows = []
    for row in t.rows:
        seen, cells = set(), []
        for cell in row.cells:
            # A merged cell repeats across the span: it stands once.
            cells.append("" if id(cell._tc) in seen else cell.text.strip())
            seen.add(id(cell._tc))
        rows.append(cells)
    header: list[str] = []
    for head, notes, r in tables.split(rows):
        above = "; ".join(["; ".join(filter(None, rows[i])) for i in notes])
        cells = rows[head if r is None else r]
        if r is None:
            header = cells
        ucol = tables.unit_column(header)
        for c, text in enumerate(cells):
            if not text:
                continue
            place = {"table": n, "row": (head if r is None else r) + 1, "col": c + 1}
            if heading:
                place["heading"] = heading
            if r is not None and head is not None:
                h = header[c] if c < len(header) else ""
                tables.surround(place, h, cells[0] if c else None, above)
                unit = cells[ucol] if ucol is not None and ucol < len(cells) else None
                reading.lines.append({"text": text, "place": place})
                tables.cell(reading, text, place, h, unit, c == ucol)
            else:
                reading.line(text, place)
