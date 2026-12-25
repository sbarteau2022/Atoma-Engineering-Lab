"""DXF reader: every text-bearing entity (TEXT, MTEXT, ATTRIB, DIMENSION,
MULTILEADER) in model space and in every layout and block, with its layer,
handle and position; the drawing's unit header. Uses ezdxf.

Provenance: written in this repository (PLE readers, 2026-12-25).
"""

from __future__ import annotations

from pathlib import Path

import ezdxf
from ezdxf import recover

from .facts import Fact, Reading, Unread, revision_hints

# $INSUNITS codes (DXF reference, HEADER section).
INSUNITS = {0: "unitless", 1: "in", 2: "ft", 3: "mi", 4: "mm", 5: "cm", 6: "m", 7: "km", 14: "dm"}


def _xy(p) -> list:
    return [round(float(p[0]), 4), round(float(p[1]), 4)]


def read(path: Path, reading: Reading, render_dir: Path | None) -> None:
    revision_hints(reading, path.name, "file name")
    try:
        doc = ezdxf.readfile(path)
        fixes = None
    except ezdxf.DXFStructureError:
        doc, auditor = recover.readfile(path)
        fixes = len(auditor.fixes)
    if fixes:
        reading.unread.append(Unread({"document": True}, f"damaged DXF recovered with {fixes} fixes; check counts"))
    units = doc.header.get("$INSUNITS", 0)
    reading.add(Fact("header", INSUNITS.get(units, str(units)), None, {"header": "$INSUNITS"},
                     f"$INSUNITS = {units}"))
    spaces = [("model", doc.modelspace())]
    spaces += [(f"layout {l.name}", l) for l in doc.layouts if l.name != "Model"]
    geometry: dict[tuple[str, str], int] = {}
    for where, space in spaces:
        for e in space:
            _walk(e, where, reading, geometry, block=None, depth=0)
    for (layer, kind), n in sorted(geometry.items()):
        reading.unread.append(Unread({"layer": layer, "entity": kind},
                                     f"{n} {kind} geometry entities: shapes are not read as facts"))
    if geometry:
        _render(doc, path, reading, render_dir)


_TEXTUAL = {"TEXT", "ATTRIB", "ATTDEF", "MTEXT", "DIMENSION", "MULTILEADER"}


def _walk(e, where: str, reading: Reading, geometry: dict, block: str | None, depth: int) -> None:
    kind = e.dxftype()
    if kind == "INSERT":
        name = e.dxf.name
        for a in e.attribs:
            _entity(a, where, reading, block=name)
        if depth >= 8:
            reading.unread.append(Unread({"space": where, "block": name}, "blocks nested deeper than 8: not expanded"))
            return
        try:
            inner = list(e.virtual_entities())
        except Exception as exc:
            reading.unread.append(Unread({"space": where, "block": name, "handle": e.dxf.handle},
                                         f"block could not be expanded: {type(exc).__name__}: {exc}"))
            return
        for v in inner:
            if v.dxftype() == "ATTDEF":
                continue  # template for the ATTRIBs read above
            _walk(v, where, reading, geometry, block=name if block is None else f"{block}/{name}", depth=depth + 1)
    elif kind in _TEXTUAL:
        _entity(e, where, reading, block=block)
    else:
        key = (e.dxf.get("layer", "0"), kind)
        geometry[key] = geometry.get(key, 0) + 1


def _render(doc, path: Path, reading: Reading, render_dir: Path | None) -> None:
    """Draws model space to a PNG so the model can look at the linework."""
    if render_dir is None:
        reading.unread.append(Unread({"space": "model"}, "drawing not rendered: no render folder given"))
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        from ezdxf.addons.drawing import matplotlib as dxf_mpl
    except ImportError as exc:
        reading.unread.append(Unread({"space": "model"}, f"drawing not rendered: {exc}"))
        return
    render_dir.mkdir(parents=True, exist_ok=True)
    out = render_dir / f"{path.stem}.model.png"
    dxf_mpl.qsave(doc.modelspace(), str(out), dpi=150)
    reading.unread.append(Unread({"space": "model"}, "linework rendered as an image for visual reading",
                                 rendered=str(out)))


def _entity(e, where: str, reading: Reading, block: str | None = None) -> None:
    kind = e.dxftype()
    place = {"space": where, "layer": e.dxf.get("layer", "0"), "handle": e.dxf.get("handle"), "entity": kind}
    if block:
        place["block"] = block
    text = None
    if kind in ("TEXT", "ATTRIB", "ATTDEF"):
        text = e.dxf.get("text", "")
        place["at"] = _xy(e.dxf.insert)
        if kind != "TEXT":
            place["tag"] = e.dxf.get("tag")
    elif kind == "MTEXT":
        text = e.plain_text()
        place["at"] = _xy(e.dxf.insert)
    elif kind == "DIMENSION":
        measured = e.get_measurement()
        override = e.dxf.get("text", "")
        shown = override if override not in ("", "<>") else None
        place["at"] = _xy(e.dxf.get("text_midpoint", (0, 0)))
        value = f"{measured:.6f}".rstrip("0").rstrip(".") if isinstance(measured, float) else str(measured)
        extra = {"measured": value}
        if shown:
            extra["text_override"] = shown
        reading.add(Fact("entity", value, None, place,
                         shown or f"dimension measuring {value} drawing units", extra=extra))
        return
    elif kind == "MULTILEADER":
        ctx = e.context
        if ctx.mtext is not None:
            text = ctx.mtext.default_content
    if text and text.strip():
        reading.line(text, place)
        revision_hints(reading, text, f"{where} {kind} {place['handle']}")
