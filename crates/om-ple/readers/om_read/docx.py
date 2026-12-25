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
    for block in d.iter_inner_content():
        if isinstance(block, Paragraph):
            para_no += 1
            if block.text.strip():
                place = {"paragraph": para_no}
                if block.style is not None and block.style.name:
                    place["style"] = block.style.name
                reading.line(block.text, place)
                if para_no <= 40:
                    revision_hints(reading, block.text, f"paragraph {para_no}")
        elif isinstance(block, Table):
            table_no += 1
            _table(block, table_no, reading)
    pics = [r for r in d.part.rels.values() if "image" in r.reltype]
    if pics:
        reading.unread.append(Unread({"images": len(pics)}, "embedded images: content not read as text"))
    if d.part.package is not None:
        for rel in d.part.rels.values():
            if "comments" in rel.reltype:
                reading.unread.append(Unread({"part": "comments"}, "review comments present: not read"))
                break


def _table(t: Table, n: int, reading: Reading) -> None:
    header = None
    for r, row in enumerate(t.rows, 1):
        seen = set()
        cells = []
        for c, cell in enumerate(row.cells, 1):
            if id(cell._tc) in seen:  # a merged cell repeats across the span
                continue
            seen.add(id(cell._tc))
            cells.append((c, cell.text.strip()))
        if header is None:
            header = {c: txt for c, txt in cells}
        for c, txt in cells:
            if txt:
                place = {"table": n, "row": r, "col": c}
                if r > 1 and header.get(c):
                    place["column_header"] = header[c]
                reading.line(txt, place)
