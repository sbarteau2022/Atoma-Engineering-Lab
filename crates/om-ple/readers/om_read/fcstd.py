"""FreeCAD reader: the document's own properties, then each object with its
type, dimensions, placement, links, constraints, spreadsheet cells and
expressions, and the extent of its shape's vertices.

Provenance: written in this repository (PLE readers, 2026-12-30). No source
file is carried and no library is used: an FCStd file is a ZIP archive whose
`Document.xml` holds the objects and whose `.brp` files hold their shapes in
Open CASCADE's text form.

Lengths in an FCStd file are in millimetres and angles in degrees, whatever
the drawing shows: FreeCAD stores its internal units. Values stand as the file
writes them, without the zeros after the last digit.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .facts import Malformed, Reading, Unread, revision_hints

# The largest part that is taken out of one file.
MOST_BYTES = 64 << 20
# More constraints, cells or links of one object than this are counted.
MOST_LISTED = 500
# The last word of a property's type, and the unit of its value.
UNITS = {"Length": "mm", "Distance": "mm", "QuantityConstraint": "mm", "Angle": "deg", "Area": "mm2", "Volume": "mm3"}
# What says how the program shows an object, or is empty in almost every file.
SKIPPED = {"Label", "Label2", "Visibility", "ExpressionEngine", "MapPathParameter", "MapReversed", "Uid", "Id"}
CONSTRAINTS = {6: "distance", 7: "distance in x", 8: "distance in y", 9: "angle", 11: "radius", 18: "diameter"}
_VERTEX = re.compile(r"^Ve\s+\S+\s+(\S+) (\S+) (\S+)\s*$", re.M)
_LOCATIONS = re.compile(r"^Locations (\d+)\s*$", re.M)


def number(text: str) -> str:
    """The decimal as written, without the zeros after its last digit."""
    try:
        d = Decimal(text)
    except InvalidOperation:
        return text
    if not d.is_finite():
        return text
    plain = f"{d:f}"
    plain = plain.rstrip("0").rstrip(".") if "." in plain else plain
    return "0" if plain in ("-0", "") else plain


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    revision_hints(reading, path.name, "file name")
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise Malformed(f"not a FreeCAD file: {exc}") from exc
    with archive:
        try:
            root = ET.fromstring(_part(archive, "Document.xml"))
        except KeyError:
            raise Malformed("not a FreeCAD file: it has no Document.xml") from None
        except ET.ParseError as exc:
            raise Malformed(f"its Document.xml is cut short or damaged: {exc}") from exc
        for name, value in _values(root.find("Properties")):
            reading.line(f"{name}: {value}", {"document_property": name})
            revision_hints(reading, value, f"document property {name}")
        kinds = {o.get("name"): o.get("type") for o in root.findall("Objects/Object")}
        reading.line(f"{len(kinds)} objects; lengths in mm, angles in deg", {"part": "Document.xml"})
        for data in root.findall("ObjectData/Object"):
            _object(archive, data, kinds, reading)


def _part(archive: zipfile.ZipFile, name: str) -> bytes:
    if archive.getinfo(name).file_size > MOST_BYTES:
        raise Malformed(f"{name} is larger than 64 MiB")
    try:
        return archive.read(name)
    except (zipfile.BadZipFile, OSError, EOFError, RuntimeError, NotImplementedError, ValueError) as exc:
        raise Malformed(f"{name} cannot be taken out: {exc}") from exc


def _object(archive: zipfile.ZipFile, data: ET.Element, kinds: dict, reading: Reading) -> None:
    name = data.get("name") or "?"
    properties = data.find("Properties")
    label = next((p.find("String").get("value") for p in _all(properties)
                  if p.get("name") == "Label" and p.find("String") is not None), None)
    place = {"object": name}
    if label and label != name:
        place["label"] = label
    reading.line(f"{label or name} ({kinds.get(name) or 'type not given'})", place)
    for key, value in _values(properties):
        reading.line(f"{key}: {value}", {**place, "property": key})
    for p in _all(properties):
        kind = (p.get("type") or "").rsplit("Property", 1)[-1]
        if kind == "ConstraintList":
            _constraints(p, place, reading)
        elif kind == "PartShape":
            _shape(archive, p, place, reading)
        for cell in _some(p.findall("Cells/Cell"), "cells", place, reading):
            if cell.get("content"):
                alias = f" ({cell.get('alias')})" if cell.get("alias") else ""
                reading.line(f"{cell.get('content').removeprefix(chr(39))}{alias}", {**place, "cell": cell.get("address")})
        for e in p.iter("Expression"):
            reading.line(f"{e.get('path')} = {e.get('expression')}", {**place, "part": "expression"})


def _all(properties: ET.Element | None) -> list:
    return [] if properties is None else properties.findall("Property")


def _some(items: list, what: str, place: dict, reading: Reading) -> list:
    if len(items) > MOST_LISTED:
        reading.unread.append(Unread(dict(place), f"{len(items) - MOST_LISTED} more {what} not listed"))
    return items[:MOST_LISTED]


def _values(properties: ET.Element | None):
    """The name and the value in words of each property that has one."""
    for p in _all(properties):
        name, kind = p.get("name") or "?", (p.get("type") or "").rsplit("Property", 1)[-1]
        child = next(iter(p), None)
        if child is None or name in SKIPPED:
            continue
        if child.tag == "Float":
            unit = UNITS.get(kind)
            yield name, number(child.get("value", "")) + (f" {unit}" if unit else "")
        elif child.tag in ("String", "Integer", "Uuid", "Link"):
            if child.get("value"):
                chosen = child.get("value")
                names = [e.get("value") for e in p.findall("CustomEnumList/Enum")]
                if child.tag == "Integer" and chosen.isdigit() and int(chosen) < len(names):
                    chosen = names[int(chosen)]
                yield name, chosen
        elif child.tag == "PropertyPlacement":
            at = [number(child.get(k, "0")) for k in ("Px", "Py", "Pz")]
            q = [number(child.get(k, "0")) for k in ("Q0", "Q1", "Q2", "Q3")]
            if at != ["0"] * 3 or q[:3] != ["0"] * 3:
                turned = "" if q[:3] == ["0"] * 3 else f", turned by the quaternion ({', '.join(q)})"
                yield name, f"at ({', '.join(at)}) mm{turned}"
        elif child.tag == "PropertyVector":
            yield name, f"({', '.join(number(child.get(k, '0')) for k in ('valueX', 'valueY', 'valueZ'))})"
        elif child.tag == "Map":
            pairs = [f"{i.get('key')}={i.get('value')}" for i in child.findall("Item")]
            if pairs:
                yield name, "; ".join(pairs)
        elif child.tag in ("LinkList", "LinkSubList", "StringList", "FloatList"):
            items = [i.get("value") or i.get("obj") or "" for i in child]
            if any(items):
                yield name, ", ".join(items[:MOST_LISTED])
        elif child.tag == "LinkSub" and child.get("value"):
            parts = ", ".join(i.get("value", "") for i in child)
            yield name, child.get("value") + (f" [{parts}]" if parts else "")


def _constraints(p: ET.Element, place: dict, reading: Reading) -> None:
    sized = [c for c in p.iter("Constrain") if c.get("Type", "").isdigit() and int(c.get("Type")) in CONSTRAINTS]
    for n, c in enumerate(_some(sized, "constraints", place, reading), 1):
        kind = int(c.get("Type"))
        # An angle is stored in radians here, unlike an angle property.
        unit = "rad" if kind == 9 else "mm"
        named = f"{c.get('Name')}: " if c.get("Name") else ""
        note = "" if c.get("IsDriving", "1") == "1" else " (follows from the others)"
        reading.line(f"{named}{CONSTRAINTS[kind]} {number(c.get('Value', ''))} {unit}{note}", {**place, "constraint": n})


def _shape(archive: zipfile.ZipFile, p: ET.Element, place: dict, reading: Reading) -> None:
    part = p.find("Part")
    file = part.get("file") if part is not None else None
    if not file:
        return
    where = {**place, "shape": file}
    try:
        text = _part(archive, file).decode("latin-1")
    except KeyError:
        raise Malformed(f"the shape of {place['object']} ({file}) is not in the file") from None
    if not text.strip():
        return
    points = [m.groups() for m in _VERTEX.finditer(text)]
    if not points:
        reading.unread.append(Unread(where, "its shape was not read: no vertex in Open CASCADE's text form"))
        return
    moved = _LOCATIONS.search(text)
    if moved is None or moved.group(1) != "0":
        reading.unread.append(Unread(where, "the extent of its shape was not read: its parts have places of their own; ask FreeCAD"))
        return
    try:
        axes = [sorted(map(Decimal, axis)) for axis in zip(*points)]
    except InvalidOperation:
        raise Malformed(f"a vertex of {file} is no number") from None
    spans = "; ".join(f"{a} {number(str(v[0]))} to {number(str(v[-1]))} mm" for a, v in zip("xyz", axes))
    reading.line(f"vertices reach {spans}", where)
    reading.unread.append(Unread(where, "curves and faces were not read: a curved face can reach past the vertices"))
