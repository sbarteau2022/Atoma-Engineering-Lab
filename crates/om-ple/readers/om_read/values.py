"""Every value of a data file under a name: the place of a value in a JSON file,
sheet, row and column of a table, and of an archive each such file it holds.

Two who write the same table with its rows in another order, or with one more
column, name each value alike, so a script can set their files side by side.
Only what a cell holds is given, as written there: nothing is rounded, and a
formula that was never calculated has no value.

Provenance: written in this repository (PLE harness, gaps G6 and G7,
2026-12-30). No source file is carried.
"""

from __future__ import annotations

import json
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from . import read
from .facts import NUMBER, Malformed, row_of

FORMATS = {".json", ".csv", ".xlsx", ".xlsm", ".zip"}
# The most that is taken out of one archive.
MOST_BYTES = 512 << 20
_NAMES = ("id", "name", "label", "tag", "mark", "case")


# Prose has no stable field names across independently written answers.
# Read it only for the lead's trace, never for blind table comparison.
PROSE = {".pdf", ".docx", ".md", ".txt", ".pptx"}


def of(path: Path, *, trace=False) -> dict[str, str]:
    """The values of one file. A file with none gives none; a file that cannot
    be opened raises."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        out: dict[str, str] = {}
        _json(json.loads(path.read_bytes().decode("utf-8-sig"), parse_float=_Raw, parse_int=_Raw), "", out)
        return out
    if suffix == ".zip":
        return _archive(path, trace)
    if trace and suffix in PROSE:
        reading = read(path)
        if reading.broken:
            raise Malformed(reading.broken)
        if not reading.lines and not reading.facts:
            raise Malformed("no extractable text; inspect the rendered pages")
        return {
            f"{json.dumps(f.place, sort_keys=True, ensure_ascii=False)} #{i} ({f.unit})":
            f"{f.value} {f.unit}"
            for i, f in enumerate(reading.facts) if f.kind == "quantity" and f.unit
        }
    if suffix not in FORMATS:
        raise Malformed(f"no values are taken from {suffix or 'a file without an ending'}")
    reading = read(path)
    if reading.broken:
        raise Malformed(reading.broken)
    return _table(reading)


def excerpt(path: Path, member: str = "") -> str:
    """Read a bounded snapshot. Member names never become filesystem paths."""
    if member:
        if path.suffix.lower() != ".zip":
            raise Malformed("expected a ZIP")
        with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
            matches = [m for m in z.infolist() if m.filename == member and not m.is_dir()]
            if len(matches) != 1 or matches[0].file_size > 48 << 20:
                raise Malformed("missing, duplicate or oversized member")
            p = Path(tmp) / ("item" + PurePosixPath(member).suffix)
            p.write_bytes(z.read(matches[0]))
            return excerpt(p)
    if path.suffix.lower() in {".json", ".csv", ".txt", ".md", ".py"}:
        return path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() not in PROSE | {".xlsx", ".xlsm"}:
        raise Malformed("unsupported evidence format")
    r = read(path)
    if r.broken:
        raise Malformed(r.broken)
    # Only original text and displayed values. Avoid diagnostics and metadata.
    return "\n".join(dict.fromkeys([line["text"] for line in r.lines] +
                                   [f.source_text for f in r.facts if f.source_text]))


class _Raw(str):
    """A number of a JSON file with its digits as written."""


def _archive(path: Path, trace: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    taken = 0
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as tmp:
        for n, m in enumerate(archive.infolist()):
            suffix = PurePosixPath(m.filename).suffix.lower()
            # An archive in an archive is listed by the ZIP reader, not opened.
            if m.is_dir() or suffix == ".zip" or not (suffix in FORMATS or trace and suffix in PROSE):
                continue
            taken += m.file_size
            if taken > MOST_BYTES:
                raise Malformed("the archive holds more than 512 MiB")
            one = Path(tmp) / f"{n}{suffix}"
            one.write_bytes(archive.read(m))
            for name, value in of(one, trace=trace).items():
                out[f"{m.filename}: {name}"] = value
            one.unlink()
    return out


def _json(node, at: str, out: dict[str, str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            _json(value, f"{at}.{key}" if at else key, out)
    elif isinstance(node, list):
        for name, value in zip(_elements(node), node):
            _json(value, f"{at}[{name}]", out)
    elif isinstance(node, str):
        out[at] = str(node)
    else:
        out[at] = json.dumps(node)


def _elements(items: list) -> list[str]:
    """Each element by its own name where every one has one and no two the
    same, or else by its number."""
    for key in _NAMES:
        names = [i.get(key) for i in items if isinstance(i, dict)]
        if len(names) == len(items) and all(type(n) is str for n in names) and len(set(names)) == len(names):
            return names
    return [str(i) for i in range(len(items))]


def _table(reading) -> dict[str, str]:
    out: dict[str, str] = {}
    first: dict = {}  # of each row its first words
    headers = {(f.place.get("sheet"), f.place.get("column_header")) for f in reading.facts}
    # A number is no heading: a sheet that reads as if it had one is a list of
    # names and values, and each value goes by the first words of its row.
    lists = {s for s, h in headers if h and re.fullmatch(NUMBER, h)} | {
        f.place.get("sheet") for f in reading.facts if f.kind == "header" and re.fullmatch(NUMBER, f.value)}
    seen = set()
    for fact in reading.facts:
        place = fact.place
        listed = place.get("sheet") in lists
        kind = fact.kind
        if kind == "header" and listed:
            kind = "cell" if re.fullmatch(NUMBER, fact.value) else "text"
        if kind not in ("cell", "text", "reference") or fact.extra.get("error"):
            continue
        sheet, cell = place.get("sheet"), place.get("cell") or f"R{place.get('row')}C{place.get('col')}"
        # What was found inside a cell has the cell's place again.
        if (sheet, cell) in seen:
            continue
        seen.add((sheet, cell))
        header, label = place.get("column_header"), place.get("row_label")
        value = fact.value if kind == "cell" else fact.source_text.strip()
        if sheet in lists:
            header = None
        elif not header and kind == "text" and (sheet, value) in headers:
            continue
        if header and label:
            name = f"{label}.{header}"
        elif header:
            # The first cell of a row names the row, and is no result.
            continue
        elif row_of(place) in first:
            name = first[row_of(place)]
        elif kind == "text":
            first[row_of(place)] = value
            continue
        else:
            name = cell
        name = f"{sheet}!{name}" if sheet else name
        at, again = name, 2
        while at in out:
            at, again = f"{name} #{again}", again + 1
        out[at] = value
    return out
