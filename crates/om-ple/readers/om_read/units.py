"""The units the readers know: every spelling, its one name, and its scale, so
that two statements of a value can be compared.

The table is units.json. Each name om-calc has too must have om-calc's scale
there; a test of om-ple holds the two against each other. Scales are exact
fractions, never floats.

Provenance: written in this repository (packet GIVENS-1, 2026-12-28).
"""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

TABLE = json.loads((Path(__file__).parent / "units.json").read_text(encoding="utf-8"))
# Every spelling the table knows.
SPELLINGS = [s for name, row in TABLE.items() for s in (name, *row.get("as", ()))]
_NAME = {s: name for name, row in TABLE.items() for s in (name, *row.get("as", ()))}
# How far two values may differ and still be one, once converted: the rounding
# of a converted value. Values in one unit must be equal.
ROUNDED = Fraction(1, 200)


def spell(unit: str | None) -> str | None:
    """The one name of a unit as printed: "kN/m³" as "kN/m3", "minutes" as
    "min". None when a part of it is not known."""
    if not unit:
        return None
    unit = unit.strip()
    if unit in _NAME:
        return _NAME[unit]
    parts = [_NAME.get(p.strip()) for p in unit.split("/")]
    return "/".join(parts) if len(parts) > 1 and all(parts) else None


def _scaled(value: str, unit: str | None):
    """The value in base units and its kind of quantity, or None."""
    try:
        number = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    if not unit:
        return number, ()
    name = spell(unit)
    if name is None:
        return number, (unit,)
    kinds = []
    for i, part in enumerate([name] if name in TABLE else name.split("/")):
        row = TABLE.get(part) or {"kind": part, "si": "1"}
        scale = Fraction(row["si"])
        number = number / scale if i else number * scale + (Fraction(row.get("zero", 0)) if "/" not in name else 0)
        kinds.append(row["kind"])
    # Two spellings of one kind: a force on an area is a pressure, and so on.
    kind = {("force", "area"): "stress", ("force", "length"): "line", ("force", "volume"): "weight",
            ("length", "time"): "speed", ("volume", "time"): "flow"}.get(tuple(kinds))
    return number, (kind,) if kind else tuple(kinds)


def alike(unit: str | None, other: str | None) -> bool:
    """Whether the two units measure the same kind of quantity."""
    return _scaled("1", unit)[1] == _scaled("1", other)[1]


def same(value: str, unit: str | None, other: str, other_unit: str | None) -> bool:
    """Whether two values with their units are one value."""
    a, b = _scaled(value, unit), _scaled(other, other_unit)
    if a is None or b is None or a[1] != b[1]:
        return False
    if spell(unit) == spell(other_unit):
        return a[0] == b[0]
    return abs(a[0] - b[0]) <= ROUNDED * max(abs(a[0]), abs(b[0]))


def apart(value: str, unit: str | None, other: str, other_unit: str | None) -> Fraction:
    """How far two values lie from each other: in base units if they are of
    one kind, else as numbers; 0 where one of them is no number."""
    if not alike(unit, other_unit):
        unit = other_unit = None
    a, b = _scaled(value, unit), _scaled(other, other_unit)
    return abs(a[0] - b[0]) if a and b else Fraction(0)
