"""PowerPoint reader: the text of every slide in the order they are shown, its
tables cell by cell, and the speaker's notes.

Provenance: written in this repository (PLE readers, 2026-12-30). No source
file is carried and no library is used: a .pptx file is a ZIP archive of XML
parts, named by ECMA-376 (Office Open XML).
"""

from __future__ import annotations

import posixpath
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from . import tables
from .facts import Malformed, Reading, Unread, revision_hints

# The largest part that is taken out of one file.
MOST_BYTES = 64 << 20
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    revision_hints(reading, path.name, "file name")
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise Malformed(f"not a PowerPoint file: {exc}") from exc
    with archive:
        main = "ppt/presentation.xml"
        links = _links(archive, main)
        slides = _part(archive, main).findall(f"{_P}sldIdLst/{_P}sldId")
        if not slides:
            raise Malformed("the presentation has no slide")
        count = 0
        for n, slide in enumerate(slides, 1):
            _, name = links.get(slide.get(f"{_R}id"), ("", ""))
            root = _part(archive, name)
            place = {"slide": n}
            if root.get("show") == "0":
                reading.line("(this slide is hidden)", dict(place))
            count = _slide(root, place, count, reading)
            for kind, target in _links(archive, name).values():
                if kind == "notesSlide":
                    _text(_part(archive, target), {**place, "part": "notes"}, reading)
                elif kind in ("image", "chart", "diagramData", "video", "comments"):
                    reading.unread.append(Unread(dict(place), f"{kind} not read: {posixpath.basename(target)}"))


def _part(archive: zipfile.ZipFile, name: str) -> ET.Element:
    try:
        if archive.getinfo(name).file_size > MOST_BYTES:
            raise Malformed(f"{name} is larger than 64 MiB")
        return ET.fromstring(archive.read(name))
    except KeyError:
        raise Malformed(f"the part {name or 'of a slide'} is missing") from None
    except (ET.ParseError, zipfile.BadZipFile, OSError, EOFError, RuntimeError, NotImplementedError, ValueError) as exc:
        raise Malformed(f"{name} cannot be read: {exc}") from exc


def _links(archive: zipfile.ZipFile, name: str) -> dict:
    """Of each relation of a part, its id: the last word of its kind, its part."""
    folder, file = posixpath.split(name)
    rels = f"{folder}/_rels/{file}.rels"
    if rels not in archive.namelist():
        return {}
    out = {}
    for r in _part(archive, rels):
        target = r.get("Target", "")
        if r.get("TargetMode") != "External":
            whole = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(folder, target))
            out[r.get("Id")] = (r.get("Type", "").rsplit("/", 1)[-1], whole)
    return out


def _words(paragraph: ET.Element) -> str:
    return "".join(t.text or "" if t.tag == f"{_A}t" else "\n" if t.tag == f"{_A}br" else "" for t in paragraph.iter())


def _slide(root: ET.Element, place: dict, count: int, reading: Reading) -> int:
    title = ""
    for shape in root.iter(f"{_P}sp"):
        kind = shape.find(f"{_P}nvSpPr/{_P}nvPr/{_P}ph")
        if kind is not None and kind.get("type") in ("title", "ctrTitle"):
            title = " ".join(_words(p) for p in shape.iter(f"{_A}p")).strip()
            break
    # In the order of the file, text and tables alike.
    for shape in root.iter():
        if shape.tag == f"{_P}sp":
            _text(shape, {**place, **({"heading": title} if title else {})}, reading)
        elif shape.tag == f"{_A}tbl":
            count += 1
            rows = []
            for row in shape.findall(f"{_A}tr"):
                cells = []
                for cell in row.findall(f"{_A}tc"):
                    merged = cell.get("hMerge") in ("1", "true") or cell.get("vMerge") in ("1", "true")
                    words = "\n".join(_words(p) for p in cell.iter(f"{_A}p")).strip()
                    cells.append("" if merged else words)
                rows.append(cells)
            tables.put(rows, {"table": count}, {**place, **({"heading": title} if title else {})}, reading)
    return count


def _text(root: ET.Element, place: dict, reading: Reading) -> None:
    for p in root.iter(f"{_A}p"):
        words = _words(p).strip()
        if words:
            reading.line(words, dict(place))
            revision_hints(reading, words, f"slide {place['slide']}")
