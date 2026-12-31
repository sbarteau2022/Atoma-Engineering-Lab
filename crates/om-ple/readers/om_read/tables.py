"""What a table's cell needs around it: the table's header row below any notes,
the notes, the row's label, and the cell's unit.

One rule for every format, so a csv file, a sheet and a table of a word file
are read alike.

Provenance: written in this repository (packet GIVENS-1, 2026-12-28).
"""

from __future__ import annotations

import re

from .facts import NUMBER, QUANTITY, UNIT, Fact, Reading, exact_decimal
from .units import spell

# A header's last word -> unit, where the header is written in one case with
# underscores ("span_ft"). Only words that are unambiguous as a suffix.
HEADER_UNITS = {
    "ft": "ft", "feet": "ft", "in": "in", "inch": "in", "mm": "mm", "cm": "cm", "m": "m", "km": "km",
    "sf": "sf", "sqft": "sf", "ft2": "ft2", "m2": "m2", "cy": "cy", "m3": "m3", "ft3": "ft3",
    "lb": "lb", "lbs": "lb", "lbf": "lbf", "kip": "kip", "kips": "kip", "kn": "kN", "n": "N", "t": "t",
    "kg": "kg", "psf": "psf", "psi": "psi", "ksi": "ksi", "ksf": "ksf", "pcf": "pcf", "plf": "plf",
    "klf": "klf", "kpa": "kPa", "mpa": "MPa", "pa": "Pa",
    "kv": "kV", "v": "V", "volts": "V", "kva": "kVA", "mva": "MVA", "kw": "kW", "mw": "MW", "w": "W", "watts": "W",
    "kvar": "kVAR", "amps": "A", "amp": "A", "ka": "kA", "hz": "Hz", "ohm": "ohm", "ohms": "ohm",
    "kcmil": "kcmil", "awg": "AWG",
    "days": "days", "day": "days", "hours": "h", "hrs": "h", "hr": "h", "h": "h", "min": "min",
    "mins": "min", "sec": "s", "s": "s", "weeks": "weeks", "years": "yr", "yr": "yr",
    "mph": "mph", "fps": "ft/s", "gpm": "gpm", "cfm": "cfm", "degf": "°F", "degc": "°C",
    "pct": "%", "percent": "%", "usd": "USD", "btu": "Btu", "btuh": "Btuh", "mbh": "MBH", "hp": "hp",
}
# Written with spaces, "lead in" and "zone a" name no unit; these words do.
_ALONE = {k for k in HEADER_UNITS if len(k) > 2} - {"day", "min", "sec", "inch"} | {"kw", "kv", "ka", "cy", "sf"}
_BELOW = {"m": "m", "m2": "m2", "m3": "m3", "ft": "ft", "ft2": "ft2", "ft3": "ft3", "s": "s", "h": "h"}
UNIT_COLUMNS = {"unit", "units", "uom"}
REFERENCE_COLUMNS = {"clause", "section", "article", "table", "ref", "reference", "code_ref"}
_BRACKET = re.compile(r"[(\[]([^()\[\]]+)[)\]]\s*$")


def _printed(text: str) -> str | None:
    """The unit a bracket holds: all of it, or its first word ("ft of water")."""
    text = text.strip()
    if spell(text):
        return text
    first = text.split()[0] if text.split() else ""
    return first if len(text.split()) > 1 and len(first) > 1 and first != "in" and spell(first) else None


def header_unit(header: str) -> str | None:
    """'Weight (kN/m3)' -> 'kN/m3'; 'Load, psf' -> 'psf'; 'radius_ft' -> 'ft';
    'load_lb_per_bay' -> 'lb/bay'; 'mass_kg_m3' -> 'kg/m3'."""
    header = header.strip()
    bracket = _BRACKET.search(header)
    if bracket:
        return _printed(bracket.group(1))
    if "," in header and spell(header.rsplit(",", 1)[1].strip()):
        return header.rsplit(",", 1)[1].strip()
    snake = " " not in header
    toks = re.split(r"[-_\s]+", header.lower())
    if "per" in toks[1:-1]:
        i = len(toks) - 1 - toks[::-1].index("per")
        num = HEADER_UNITS.get(toks[i - 1])
        if num and i == len(toks) - 2:
            return f"{num}/{HEADER_UNITS.get(toks[-1], toks[-1])}"
    if snake and len(toks) > 2 and toks[-1] in _BELOW and toks[-2] in ("kg", "kn", "lb", "w", "n", "g", "gpm", "cfm"):
        return f"{HEADER_UNITS.get(toks[-2], toks[-2])}/{_BELOW[toks[-1]]}"
    if snake and len(toks) > 1 and toks[-1] in ("c", "f") and any(t.startswith("temp") for t in toks):
        return {"c": "°C", "f": "°F"}[toks[-1]]
    if snake and len(toks) > 1 or toks[-1] in _ALONE:
        return HEADER_UNITS.get(toks[-1])
    return None


# "Loads in kW", "All levels are in m": the unit of the columns of that name.
_NOTE_UNIT = re.compile(rf"(?i:\s*(?:all\s+)?(?P<what>[a-z]+)\s+(?:are\s+|is\s+)?(?:given\s+)?in)\s+(?P<unit>{UNIT})\s*\.?\s*")


def note_unit(notes: str, header: str) -> str | None:
    """The unit a note above the table gives the columns under `header`."""
    stem = lambda word: word.lower().rstrip("s")
    words = {stem(w) for w in re.split(r"[^A-Za-z]+", header) if w}
    for note in notes.split(";"):
        # A rainfall intensity table puts return periods above the rates.
        # Scope flow units to airflow columns, never to pressure or speed.
        if re.fullmatch(r"\d+(?:[- ]year| yr)", header, re.I):
            rate = re.fullmatch(r"\s*rainfall intensity in (in/h|mm/h)\.?\s*", note, re.I)
            if rate:
                return rate.group(1).lower()
        if header.lower() in {"supply", "supply air", "return air", "outdoor air", "exhaust air", "airflow"}:
            flow = re.search(r"(?:^|,)\s*all flows (?:in )?(cfm|L/s|m3/s)\.?\s*$", note, re.I)
            if flow:
                return {"cfm":"cfm", "l/s":"L/s", "m3/s":"m3/s"}[flow.group(1).lower()]
        m = _NOTE_UNIT.fullmatch(note)
        if m and spell(m.group("unit")) and stem(m.group("what")) in words:
            return m.group("unit")
    return None


def _numeric(cell: str) -> bool:
    return bool(re.fullmatch(NUMBER, cell.strip()))


def split(rows: list[list[str]]):
    """The rows of a sheet as `(header row or None, notes, row)`, one for each
    row that is not empty, header rows as themselves with `row` None. Rows are
    given by their place in `rows`. A note is a row above a table that does
    not have the table's shape: a title, "all levels in m". After an empty row
    a new table may begin."""
    filled = [[c.strip() for c in row] for row in rows]
    counts = [sum(map(bool, row)) for row in filled]
    wide = [n for n in counts if n > 1]
    usual = max(set(wide), key=lambda n: (wide.count(n), n)) if wide else 1

    def below(i: int):
        return next((j for j in range(i + 1, len(rows)) if counts[j]), None)

    def words(i: int) -> bool:
        return not any(map(_numeric, filled[i]))

    def heads(i: int) -> bool:
        n, b = counts[i], below(i)
        if not (n > 1 and n * 5 >= usual * 3 and b is not None and counts[b] > 1
                and 2 * sum(map(_numeric, filled[i])) < n):
            return False
        # "Beam list, issue 2" on the headings of three columns is a title.
        under = below(b)
        return not (n < counts[b] == usual and words(b) and under is not None and not words(under))

    first = next((i for i in range(len(rows)) if heads(i)), 0)
    head, notes, gap = None, [], False
    for i, n in enumerate(counts):
        if n == 0:
            gap = True
            continue
        if i < first:
            notes.append(i)
            yield None, (), i
            continue
        # Within a sheet only a row of nothing but words, with numbers below
        # it, starts another table.
        fresh = gap and heads(i) and words(i) and not words(below(i))
        if i == first or fresh:
            if i != first:
                notes = [j for j in notes if j > (head or 0)]
            head = i
            yield i, tuple(notes), None
        elif gap and n == 1 and usual > 2:
            notes.append(i)
            yield None, (), i
        else:
            yield head, tuple(notes), i
        gap = False


def surround(place: dict, header: str, label: str | None, notes: str) -> dict:
    """The place of a cell with what gives it its meaning."""
    if header:
        place["column_header"] = header
    if label:
        place["row_label"] = label
    if notes:
        place["note"] = notes
    return place


def unit_column(header: list[str]) -> int | None:
    return next((i for i, h in enumerate(header) if h.strip().lower() in UNIT_COLUMNS), None)


def fill_units(reading: Reading, before: int, header: str, row_unit: str | None) -> None:
    """Gives the facts added since `before` a unit the cell does not print:
    the one its header names, else the row's unit column."""
    named = header_unit(header)
    if row_unit and not spell(row_unit) and spell(row_unit.split()[0]):
        row_unit = row_unit.split()[0]  # "% FLA": a unit and what it is of
    fill, source = (named, "column header") if named else (row_unit, "unit column")
    if not fill and before < len(reading.facts):
        fill, source = note_unit(reading.facts[before].place.get("note", ""), header), "note above the table"
    if fill:
        for f in reading.facts[before:]:
            if f.kind in ("cell", "quantity", "range") and f.unit is None:
                f.unit = fill
                f.extra["unit_source"] = source


def cell(reading: Reading, text: str, place: dict, header: str, row_unit: str | None, own_unit: bool) -> None:
    """Records one cell of a table: its number with its unit, or its words and
    the quantities in them. `own_unit`: this is the unit column itself."""
    v = text.strip()
    if header.strip().lower() in REFERENCE_COLUMNS:
        reading.add(Fact("reference", v, None, place, text, extra={"column": header}))
        return
    before = len(reading.facts)
    m = QUANTITY.fullmatch(v.replace("*", ""))
    if m:
        reading.add(Fact("cell", exact_decimal(m.group("num")), m.group("unit"), place, text,
                         extra={"unit_source": "cell"} if m.group("unit") else {}))
    else:
        reading.add(Fact("text", v, None, place, text))
        reading.quantities(v, place)
    if not own_unit:
        fill_units(reading, before, header, row_unit)


def put(rows: list[list[str]], table: dict, more: dict, reading) -> None:
    """Every cell of a table, with the heading of its column and the label of
    its row. `table` says which table it is; `more`, where it stands."""
    header: list[str] = []
    for head, notes, r in split(rows):
        above = "; ".join(["; ".join(filter(None, rows[i])) for i in notes])
        cells = rows[head if r is None else r]
        if r is None:
            header = cells
        ucol = unit_column(header)
        for c, text in enumerate(cells):
            if not text:
                continue
            place = {**table, "row": (head if r is None else r) + 1, "col": c + 1, **more}
            if r is not None and head is not None:
                h = header[c] if c < len(header) else ""
                surround(place, h, cells[0] if c else None, above)
                unit = cells[ucol] if ucol is not None and ucol < len(cells) else None
                reading.lines.append({"text": text, "place": place})
                cell(reading, text, place, h, unit, c == ucol)
            else:
                reading.line(text, place)
