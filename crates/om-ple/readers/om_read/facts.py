"""The common output of every reader: facts with their place and source text,
and an explicit list of what could not be read.

Provenance: written in this repository (PLE readers, 2026-12-25). No source
file is carried.

Numbers are never converted to binary floating point. A value is the exact
decimal text the document prints (thousands separators removed), so the
fixed-point calculator receives the same digits the page shows.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .units import SPELLINGS

READER_VERSION = "om_read/0.3"

# Units the dev briefs and their documents use. Longest first, so "kVA" wins
# over "V" and "ft/s" over "ft". Matched case-sensitively, because "mA" and
# "MA", "Mw" and "MW" differ.
UNITS = sorted(
    {
        # electrical
        "kV", "V", "mV", "kA", "A", "mA", "kVA", "MVA", "VA", "kVAR", "kvar", "kW", "MW", "W",
        "kWh", "MWh", "Hz", "kcmil", "MCM", "AWG", "ohm", "ohms", "Ω", "mΩ", "pu", "p.u.",
        # length, area, volume
        "mm", "cm", "m", "km", "in", "in.", "ft", "ft.", "yd", "mi", "sf", "SF", "ft2", "ft²",
        "m2", "m²", "in2", "in²", "cf", "CF", "ft3", "ft³", "m3", "m³", "cy", "CY", "gal", "L",
        # force, pressure, stress, weight
        "lb", "lbs", "lbf", "kip", "kips", "k", "kN", "N", "plf", "klf", "psf", "ksf", "psi",
        "psig", "psia", "ksi", "kPa", "MPa", "Pa", "pcf", "kg", "t", "ton", "tons",
        # flow, speed, time, temperature, energy, sound
        "gpm", "GPM", "cfm", "CFM", "L/s", "m3/s", "m³/s", "ft/s", "fps", "fpm", "mph", "m/s",
        "s", "sec", "min", "h", "hr", "hrs", "days", "day", "yr", "°F", "°C", "degF", "degC",
        "F", "C", "K", "Btu", "BTU", "MBH", "Btuh", "tons", "hp", "HP", "dB", "dBA", "dB(A)",
        "%", "percent", "fc", "lux", "lm", "W/ft2", "W/ft²", "USD", "$",
        # spelled out, as prose and code text print them
        "square feet", "sq ft", "sq. ft.", "feet", "foot", "inches", "inch", "pounds", "hours",
        "hour", "minutes", "seconds", "weeks", "months", "years", "degrees", "volts", "amperes",
        "amps", "kilovolts", "watts", "kilowatts", "acres", "acre", "ha", "cubic yards", "cubic yard",
        "cubic feet", "gallons", "minute", "year", "week", "month", "degree", "deg", "GPa", "bar", "cfs", "yd3",
    }.union(SPELLINGS),
    key=len,
    reverse=True,
)

_NUMBER = r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+−]?\.\d+"
NUMBER = _NUMBER
_ONE = "|".join(re.escape(u) for u in UNITS)
# "kN/m3" and "W/ft²" are units of their own, not "kN" and "W".
_UNIT = rf"(?:{_ONE})(?:/(?:{_ONE})(?![A-Za-z0-9]))?"
UNIT = _UNIT
# A number, optional space or hyphen ("25-year"), optional unit; the unit must
# end at a word edge.
QUANTITY = re.compile(
    rf"(?<![\w.])(?P<num>{_NUMBER})(?:[\s-]?(?P<unit>{_UNIT})(?![A-Za-z0-9]))?"
)
# "14 200 mm": one number with a space between its thousands, or two beside
# each other. Both are given, and which it is, is for the reader.
_SPACED = re.compile(
    rf"(?<![\w.,/])(?P<num>\d{{1,3}}(?:[ \u00a0\u2009\u202f]\d{{3}})+(?:\.\d+)?)[\s-]?(?P<unit>{_UNIT})(?![A-Za-z0-9])")
# "HEB 320 in S355", "14 in the north bay": the word, not the inch.
_SECTION = re.compile(r"\b(?:HE[ABM]?|IPE|IPN|UPN|UPE|UB|UC|PFC|CHS|SHS|RHS|DN)\s?$")
_WORD_IN = re.compile(r"\s(?:the|an?|this|these|which|our|your|accordance|grade)\b")
_MONEY = re.compile(rf"\$\s?(?P<num>{_NUMBER})")
# Standard, code and document designations ("NFPA 90A", "IEEE 1584", "Table 310.16"):
# the number names a document or clause, it is not a quantity.
_REFERENCE = re.compile(
    r"\b(?P<body>NFPA|IEEE|ANSI|UL|ASTM|ASCE|ACI|AISC|AWS|ASME|NEC|NESC|IEC|ISO|EN|BS|CSA|NEMA|ASHRAE|"
    r"UFC|UFGS|IBC|IPC|IMC|IFC|AASHTO|API|Section|Sect\.|Table|Article|Art\.|Figure|Fig\.|Chapter|"
    r"Clause|Note|Item|Sheet|Drawing|Dwg\.?|Detail|Appendix|Annex|Eq\.|Equation|Rule)"
    r"\s?(?P<num>[A-Z]?\d[\w.\-]*(?:/[\w.\-]+)?)"
)
# Document and item identifiers: "AB-12", "E-101", "RFI-007".
_IDENT = re.compile(r"\b(?P<id>[A-Z][A-Z0-9]{0,7}-\d[\w.\-]*)")
# Banded ranges as code tables print them: "over 50 to 200" (above 50, up to and
# including 200), "up to 50", "not exceeding 350". One fact in interval form.
_RANGE = re.compile(
    rf"(?i)\b(?:(?:over|above|more than|greater than|exceeding)\s+(?P<lo>{_NUMBER})\s*"
    rf"(?:to|through|up to|-|–)\s*(?P<hi>{_NUMBER})|(?:up to|not over|not exceeding|not more than)\s+(?P<hi2>{_NUMBER}))"
    rf"(?:\s?(?P<unit>{_UNIT})(?![A-Za-z0-9]))?"
)
# Conductor sizes: "2/0 AWG", "#4 AWG", "500 kcmil". 2/0 is one size ("two-ought").
_SIZE = re.compile(r"(?<![\w.])#?(?P<num>[1-4]/0|\d+(?:\.\d+)?)\s?(?P<unit>AWG|kcmil|MCM)(?![A-Za-z0-9])")
# Paired ratings sharing one unit: "480Y/277V", "240/120 V", "13.8/4.16 kV", "2/0 AWG" is NOT
# a pair (it is a size: 2/0 reads "two-ought"), so AWG/kcmil are left to the single rule.
_PAIR = re.compile(
    rf"(?<![\w.])(?P<a>{_NUMBER})(?P<y>[YΔD]?)/(?P<b>{_NUMBER})\s?(?P<unit>{_UNIT})(?![A-Za-z0-9])"
)

# A limit or slope as a ratio: "L/360", "3:1".
_RATIO = re.compile(r"(?<![\w/:.])(?<![A-Z]-)(?P<ratio>[LHhl]/\d+(?:\.\d+)?|\d+(?:\.\d+)?\s?:\s?\d+(?:\.\d+)?)(?![\w/:])")
_MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = re.compile(
    rf"\b(?:(?P<d>\d{{1,2}})\s(?P<m>{_MONTH}|(?:{'|'.join(x[:3] for x in _MONTH.split('|'))})\.?),?\s(?P<y>\d{{4}})"
    rf"|(?P<m2>{_MONTH})\s(?P<d2>\d{{1,2}}),?\s(?P<y2>\d{{4}})|(?P<iso>(?:19|20)\d\d-\d\d-\d\d))\b")
# An edition of a code: "2017 NEC", "ASCE/SEI 7-16", "NFPA 13, 2022 edition",
# "BS EN 1993-6:2007", "API 650, 12th edition".
_CODES = (r"NEC|NESC|IBC|IPC|IMC|IFC|IECC|NFPA|IEEE|ASCE(?:/SEI)?|ACI|AISC|ASHRAE(?:/IES)?|ASME|AASHTO|API|AWS|ANSI|"
          r"ASTM|TIA|NEMA|UL|CSA|BS|EN|ISO|IEC|DIN|HI|AWWA|SMACNA|AGMA")
EDITION = re.compile(
    rf"\b(?P<y1>(?:19|20)\d\d)\s(?P<c1>NEC|NESC|IBC|IPC|IMC|IFC|IECC)\b"
    rf"|\b(?P<c3>NEC|NESC|IBC|IPC|IMC|IFC|IECC)[\s-](?P<y4>(?:19|20)\d\d)\b"
    rf"|\b(?:(?:BS|DIN|NF|EN)\s)*(?P<c5>EN|ISO(?:/IEC)?|IEC|DIN|BS)\s?(?P<n5>\d+(?:-\d+)*)"
    rf":(?P<y5>(?:19|20)\d\d(?:\s?\+\s?A\d+:\d{{4}})*)(?:-\d\d(?!\d))?"
    rf"|\b(?:ANSI/)?(?P<c2>{_CODES})\s?(?:Std\.?\s)?(?P<n2>[A-Z]{{0,3}}\d+[A-Z]?(?:\.\d+)*)(?:/[A-Z]\d+M?)?"
    rf"(?:-(?P<y2>\d{{4}}|\d{{2}})(?!\d|[.\-]\d)|,?\s\(?(?P<y3>(?:19|20)\d\d)\)?(?:\sedition)?"
    rf"|,?\s(?P<y6>\d{{1,2}}(?:st|nd|rd|th))\sed(?:ition|\.))")

REVISION_TOKENS = re.compile(
    r"(?i)\b(rev(?:ision)?[ ._-]?[A-Z0-9]{1,3}|superseded|cancell?ed|void|draft|issued for [a-z]+|"
    r"addendum[ ._-]?\d+|change[ ._-]?\d+)\b"
)


def _iso(m: re.Match) -> str:
    if m.group("iso"):
        return m.group("iso")
    month = (m.group("m") or m.group("m2"))[:3]
    number = [x[:3] for x in _MONTH.split("|")].index(month) + 1
    return f"{m.group('y') or m.group('y2')}-{number:02d}-{int(m.group('d') or m.group('d2')):02d}"


def _code(m: re.Match) -> tuple[str, str]:
    """The code and the year or number of its edition. The NEC is NFPA 70."""
    year = next(m.group(y) for y in ("y1", "y2", "y3", "y4", "y5", "y6") if m.group(y))
    if len(year) == 2:
        year = ("20" if int(year) < 60 else "19") + year
    body = next(m.group(c) for c in ("c1", "c2", "c3", "c5") if m.group(c)).split("/")[0]
    name = f"{body} {m.group('n2') or m.group('n5') or ''}".strip()
    return {"NFPA 70": "NEC"}.get(name, name), year


def exact_decimal(text: str) -> str:
    """The digits as printed, with thousands separators and a typographic
    minus normalised. Never a float."""
    return text.replace(",", "").replace("−", "-")


@dataclass
class Fact:
    kind: str  # quantity | cell | text | header | entity | attachment
    value: str
    unit: str | None
    place: dict
    source_text: str
    document: str = ""
    revision: str | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Unread:
    place: dict
    reason: str
    rendered: str | None = None


class Malformed(ValueError):
    """The file breaks the shape its format gives it, where a reader stands on
    that shape. The words say where, so that whoever wrote the file can mend it."""


@dataclass
class Reading:
    document: str
    format: str
    sha256: str
    revision_hints: list[dict] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    unread: list[Unread] = field(default_factory=list)
    # Why the reader could not open the document at all. What `unread` lists
    # beside it is missing from a reading that still stands.
    broken: str | None = None
    # Every line of prose with its place, so a requirement with no number in
    # it ("conductors shall be copper") can still be cited word for word.
    lines: list[dict] = field(default_factory=list)

    def add(self, fact: Fact) -> None:
        fact.document = self.document
        self.facts.append(fact)

    def fail(self, reason: str) -> None:
        """The document could not be opened, and why."""
        self.unread.append(Unread({"document": True}, reason))
        self.broken = reason

    def line(self, text: str, place: dict) -> None:
        """Records one line of text and the quantities in it. A line that itself
        names a revision ("(revision C: 250)") marks its facts with it, since
        such a value may belong to another revision than the document's."""
        self.lines.append({"place": dict(place), "text": text})
        before = len(self.facts)
        self.quantities(text, place)
        named = [m.group(0) for m in REVISION_TOKENS.finditer(text)]
        if named:
            for f in self.facts[before:]:
                f.extra["line_names_revision"] = named

    def quantities(self, text: str, place: dict, kind: str = "quantity") -> int:
        """Adds one fact per number in `text`, with its unit when one follows.
        Designations ("NFPA 90A") become kind "reference", paired ratings
        ("480Y/277V") one fact with both values, money is USD. Each fact's
        extra.match is the exact characters it was read from. Returns how many
        were added."""
        claimed: list[tuple[int, int]] = []
        n = 0

        def free(a: int, b: int) -> bool:
            return all(b <= x or a >= y for x, y in claimed)

        src = text.strip()
        for m in EDITION.finditer(text):
            claimed.append(m.span())
            code, year = _code(m)
            self.add(Fact("reference", m.group(0), None, dict(place), src,
                          extra={"match": m.group(0), "code": code, "edition": year}))
            n += 1
        for kind_, rule, value in (("date", _DATE, _iso), ("ratio", _RATIO, lambda m: re.sub(r"\s", "", m.group("ratio")))):
            for m in rule.finditer(text):
                if free(*m.span()):
                    claimed.append(m.span())
                    self.add(Fact(kind_, value(m), None, dict(place), src, extra={"match": m.group(0)}))
                    n += 1
        for m in _REFERENCE.finditer(text):
            if not free(*m.span()):
                continue
            claimed.append(m.span())
            self.add(Fact("reference", f"{m.group('body')} {m.group('num')}", None, dict(place), src,
                          extra={"match": m.group(0)}))
            n += 1
        for m in _IDENT.finditer(text):
            if not free(*m.span()):
                continue
            claimed.append(m.span())
            self.add(Fact("reference", m.group("id"), None, dict(place), src, extra={"match": m.group(0)}))
            n += 1
        for m in _RANGE.finditer(text):
            if not free(*m.span()):
                continue
            claimed.append(m.span())
            lo = exact_decimal(m.group("lo")) if m.group("lo") else None
            hi = exact_decimal(m.group("hi") or m.group("hi2"))
            self.add(Fact("range", f"({lo or ''}, {hi}]", m.group("unit"), dict(place), src,
                          extra={"match": m.group(0), "lower": lo, "lower_inclusive": False,
                                 "upper": hi, "upper_inclusive": True}))
            n += 1
        for m in _SIZE.finditer(text):
            if not free(*m.span()):
                continue
            claimed.append(m.span())
            self.add(Fact(kind, m.group("num"), m.group("unit"), dict(place), src, extra={"match": m.group(0)}))
            n += 1
        for m in _PAIR.finditer(text):
            if not free(*m.span()) or m.group("unit") in ("AWG", "kcmil", "MCM"):
                continue
            claimed.append(m.span())
            a, b = exact_decimal(m.group("a")), exact_decimal(m.group("b"))
            self.add(Fact(kind, f"{a}{m.group('y')}/{b}", m.group("unit"), dict(place), src,
                          extra={"match": m.group(0), "pair": [a, b], "wye": m.group("y") or None}))
            n += 1
        for m in _MONEY.finditer(text):
            if not free(*m.span()):
                continue
            claimed.append(m.span())
            self.add(Fact(kind, exact_decimal(m.group("num")), "USD", dict(place), src, extra={"match": m.group(0)}))
            n += 1
        for m in QUANTITY.finditer(text):
            if not free(*m.span()):
                continue
            unit, match = m.group("unit"), m.group(0)
            if unit == "in" and match.endswith(" in") and (
                    _SECTION.search(text[:m.start()]) or _WORD_IN.match(text, m.end())):
                unit, match = None, m.group("num")
            self.add(Fact(kind, exact_decimal(m.group("num")), unit, dict(place), src,
                          extra={"match": match}))
            n += 1
        for m in _SPACED.finditer(text):
            if free(*m.span()):
                self.add(Fact(kind, re.sub(r"\s", "", m.group("num")), m.group("unit"), dict(place), src,
                              extra={"match": m.group(0), "read": "with a space between the thousands"}))
                n += 1
        return n

    def rows(self) -> dict:
        """The rows of the tables: of each its cells, as heading and value."""
        rows: dict = {}
        seen = set()
        for f in self.facts:
            if f.kind not in ("cell", "text", "reference", "header"):
                continue
            if not {"cell", "col", "column_header", "row_label"} & f.place.keys():
                continue
            # What was found inside a cell has the cell's place again.
            at = str([f.place.get(k) for k in ("sheet", "table", "cell", "row", "line", "col", "column_header")])
            if at not in seen:
                seen.add(at)
                rows.setdefault(row_of(f.place), []).append((f.place.get("column_header"), f.value))
        return rows

    def to_json(self) -> dict:
        # The document's own revision: hints from its file name and title (the
        # first place each reader looks), joined; else the first hint seen.
        own = [h["text"] for h in self.revision_hints
               if h["where"] in ("file name", "heading line 1", "metadata title")]
        doc_rev = "; ".join(own) if own else next((h["text"] for h in self.revision_hints), None)
        out = asdict(self)
        out["reader"] = READER_VERSION
        # A quote is checked against these, as they stand and as a survey shows them.
        places = {row_of(f.place): f.place for f in reversed(self.facts)}
        out["rows"] = [{"text": " | ".join(value for _, value in row), "shown": shown_row(row, places[at])}
                       for at, row in self.rows().items()]
        for i, f in enumerate(out["facts"], 1):
            f["id"] = f"F{i:05d}"
            if f["revision"] is None:
                f["revision"] = doc_rev
        return out


def row_of(place: dict):
    """Which row of which table a cell is in."""
    if "cell" in place:
        return place.get("sheet"), re.sub(r"\D", "", place["cell"])
    return place.get("table"), place.get("row", place.get("line"))


def shown_row(row: list, place: dict) -> str:
    """A row with the heading before each cell, and what stands above its table."""
    text = " | ".join(f"{header}={value}" if header else value for header, value in row)
    return text + (f"  (above the table: {place['note']})" if place.get("note") else "")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def revision_hints(reading: Reading, text: str, where: str) -> None:
    """Records revision words exactly as written, with where they were seen.
    Which revision governs is not decided here."""
    seen = {h["text"].lower() for h in reading.revision_hints}
    for m in REVISION_TOKENS.finditer(text):
        t = m.group(0)
        if t.lower() not in seen:
            reading.revision_hints.append({"text": t, "where": where})
            seen.add(t.lower())


def dumps(reading: Reading) -> str:
    return json.dumps(reading.to_json(), ensure_ascii=False, indent=1)
