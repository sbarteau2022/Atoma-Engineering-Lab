"""What a brief states, beside what the project's own files state.

Every value, ratio, date, revision and code edition of the brief is a claim:
it may be out of date or slightly wrong. For each this gives the statements in
the files that say the same and those of the same kind that say something else
of what seems to be the same thing. It decides nothing. Which statement
governs is for a reader who understands both; a claim with nothing beside it
stands in the brief alone.

Two statements seem to be of one thing when they share words: of the clause
or the table's header and row label first, of the sentence or the rest of the
row less. Where no statement agrees with a claim, other values of its kind are
given too, marked loose. A row or line that names another item of a family the brief names
(W1 where the brief is about W3) is not compared.

Provenance: written in this repository (packet GIVENS-1, 2026-12-28).
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from pathlib import Path

from . import read
from .facts import EDITION, Reading, row_of, shown_row
from .units import alike, apart, same

# The most statements given for one claim, of each sort.
MOST_SAME, MOST_OTHERS = 3, 5
_REVISION = re.compile(r"(?i:\brev(?:ision)?s?|\bissue)[ ._:-]{0,2}(?P<v>[A-Z]|\d{1,2})(?![A-Za-z0-9])")
_NAMED = re.compile(r"\b(?P<body>NC|RC|STC|CBR|DN|NPS|SDR|[Cc]lass|[Gg]rade|[Zz]one|[Ee]xposure|[Cc]ategory)\s?(?P<v>\d+(?:\.\d+)?|[A-F])\b")
# The grade of a material or the size of a bolt; two of one kind can be set
# side by side, and none is the name of an item.
_GRADE = re.compile(r"\b(?:(?P<concrete>L?C\d{2,3}/\d{2,3})|(?P<glulam>GL\s?\d{2}[ch]?)|(?P<steel>S(?:235|275|355|420|450|460|690))"
                    r"|(?P<bolt>M(?:8|10|12|16|20|24|27|30|33|36|39|42|48)))"
                    r"(?![\w/])")
_COUNTS = "two three four five six seven eight nine ten eleven twelve".split()
# "six anchors", "six M30 anchors": as far as the things counted.
_COUNT = re.compile(rf"\b(?P<v>(?i:{'|'.join(_COUNTS)}))(?:\s+[\w./-]+){{0,2}}?\s+[a-z]+s\b")
_STATION = re.compile(r"\b\d{1,3}\+\d{2}(?:\.\d+)?\b")
# A number that begins a designation: "6-CW-118".
_TAG = re.compile(r"\b\d+(?:-[A-Z0-9]+){2,}\b")
_ITEM = re.compile(r"\b(?P<family>[A-Z]{1,5})-?(?P<n>\d{1,5}[A-Z]?)\b")
_CODE_SPAN = re.compile(r"`[^`]*`")
_ORDER = re.compile(r"(?i)^[\s-]*(?:significant|decimals?|digits?|columns?|rows?|lines?|pages?|files?|copies|sheets?|words?|places)\b")
_SENTENCE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9$`(\"])")
_CLAUSE = re.compile(r"[;:()]|, |\s(?:and|but|while|with|from|by)\s")
_WORD = re.compile(r"[A-Za-z][a-z]+|[A-Z]{2,}|[A-Za-z]+")
_COMMON = set("""a an the of to in on at is are was were be been by for from with and or not no it its this that these
those as shall must may should will can has have had each every all any per under over above below between into than then
use used using take taken allow keep give given gives make made work stands stand runs run value values item items unit
units note number total no one two three see both which who we you our your he she they them there here so if while also
only more most less least up out off design project table row column""".split())
_ALIKE = {"embedded": "embedment", "embed": "embedment", "long": "length", "lengths": "length", "deep": "depth", "high": "height", "tall": "height", "wide": "width",
          "thick": "thickness", "thicknesses": "thickness", "heavy": "weight", "weighs": "weight", "weigh": "weight",
          "wt": "weight", "dia": "diameter", "temp": "temperature", "press": "pressure", "elev": "elevation",
          "supports": "support", "bents": "bent", "km": "length", "pf": "factor", "costs": "cost", "price": "cost"}


def _words(text: str) -> set[str]:
    out = set()
    for w in _WORD.findall(text.replace("_", " ")):
        w = w.lower()
        w = _ALIKE.get(w, w)
        if len(w) > 2 and w not in _COMMON:
            out.add(w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 4 else w)
    return out


def _items(text: str) -> set[tuple[str, str]]:
    return {(m.group("family"), m.group("n")) for m in _ITEM.finditer(_GRADE.sub(" ", text))}


def _paragraphs(reading: Reading):
    """The prose of a document as `(text, place of a character)`: a sentence
    that a line break cuts is put together again."""
    joined: list[tuple[str, dict]] = []

    def out():
        text, starts = "", []
        for part, place in joined:
            text += " " if text else ""
            starts.append((len(text), place))
            text += part
        return text, lambda at: next(p for s, p in reversed(starts) if s <= at)

    for line in reading.lines:
        text, place = line["text"].strip(), line["place"]
        if "table" in place or place.get("table_row"):
            continue
        goes_on = (joined and len(joined[-1][0]) > 45 and joined[-1][0][-1] not in ".:;!?"
                   and re.match(r"[a-z0-9(]", text) and not re.match(r"\d+[.)]\s", text))
        if joined and not goes_on:
            yield out()
            joined.clear()
        joined.append((text, place))
    if joined:
        yield out()


def _in_text(text: str):
    """The statements of one paragraph: `(quote, kind, value, unit, code,
    where it begins)`."""
    found, taken = [], []

    def add(quote, kind, value, unit, code, at):
        if all(at >= b or at + len(quote) <= a for a, b in taken):
            taken.append((at, at + len(quote)))
            found.append((quote, kind, value, unit, code, at))

    codes = [m.span() for m in EDITION.finditer(text)]
    for m in [*_STATION.finditer(text), *_TAG.finditer(text)]:
        # The number of a code in parts, "EN 1992-1-1", looks like a tag.
        if all(m.start() >= b or m.end() <= a for a, b in codes):
            taken.append(m.span())
    for m in _REVISION.finditer(text):
        add(m.group(0), "revision", m.group("v"), None, None, m.start())
    for m in _NAMED.finditer(text):
        add(m.group(0), "named", m.group("v"), None, m.group("body").lower(), m.start())
    for m in _GRADE.finditer(text):
        add(m.group(0), "grade", m.group(0).replace(" ", ""), None, m.lastgroup, m.start())
    facts = Reading("", "", "")
    facts.quantities(text, {})
    # A number that others of the text are part of comes before these.
    facts.facts.sort(key=lambda f: "read" not in f.extra)
    seen: dict[str, int] = {}
    for f in facts.facts:
        quote = f.extra["match"].strip()
        n = seen.get(quote, 0)
        seen[quote] = n + 1
        places = [m.start() for m in re.finditer(rf"(?<![\w.]){re.escape(quote)}", text)]
        if n >= len(places):
            continue
        code = f.extra.get("code")
        if f.kind in ("quantity", "ratio", "date"):
            add(quote, f.kind, f.value, f.unit, None, places[n])
        elif code:
            add(quote, "edition", f"{code} {f.extra['edition']}", None, code, places[n])
        elif f.kind == "range":
            add(quote, "quantity", f.extra["upper"], f.unit, None, places[n])
    for m in _COUNT.finditer(text):
        # The size within "six M30 anchors" is a claim of its own.
        n = str(_COUNTS.index(m.group("v").lower()) + 2)
        found.append((m.group(0), "quantity", n, None, None, m.start()))
    return found


def _around(text: str, at: int) -> tuple[str, str]:
    """The clause and the sentence that hold the character at `at`."""
    def part(rule, text, at):
        begin = 0
        for m in rule.finditer(text):
            if m.end() > at:
                return text[begin:m.start()], begin
            begin = m.end()
        return text[begin:], begin

    sentence, begin = part(_SENTENCE, text, at)
    return part(_CLAUSE, sentence, at - begin)[0], sentence


def statements(reading: Reading) -> list[dict]:
    """Every statement of a document, with the words that say what it is of."""
    name = Path(reading.document).name
    revision = reading.to_json()["facts"]
    revision = revision[0]["revision"] if revision else None
    title = " ".join(filter(None, [Path(name).stem, *(l["text"] for l in reading.lines[:1])]))
    out = []

    def add(kind, value, unit, code, near, far, text, place, about=""):
        out.append({"kind": kind, "value": value, "unit": unit, "code": code, "document": name, "revision": revision,
                    "place": {k: v for k, v in place.items() if k in ("page", "line", "row", "col", "sheet", "cell",
                                                                      "table", "paragraph", "body_line", "section")},
                    "text": text, "near": near, "far": far, "title": f"{title} {about}"})

    for text, place in _paragraphs(reading):
        for quote, kind, value, unit, code, at in _in_text(text):
            clause, sentence = _around(text, at)
            add(kind, value, unit, code, clause, f"{sentence} {place(at).get('heading', '')}", sentence, place(at), text)
    rows = reading.rows()
    done = set()
    headers = set()
    for f in reading.facts:
        header, label = f.place.get("column_header"), f.place.get("row_label")
        if header is None and label is None or f.kind == "header":
            continue
        row = rows.get(row_of(f.place), [])
        near = f"{header or ''} ; {label or ''}"
        far = " ; ".join([*(v for _, v in row), f.place.get("heading", ""), f.place.get("note", ""), f.place.get("sheet", "")])
        shown = shown_row(row, f.place)
        # A duration in a depth column describes the storm, independently
        # of the return period or drainage interval elsewhere in the row.
        scope = (f.place.get("sheet"), f.place.get("table"), header, f.place.get("note"))
        if (header and scope not in headers and re.search(r"(?i)\bdepth\b", header)
                and re.search(r"(?i)\b(return period|rainfall|storm|precipitation)\b", shown + " " + far)):
            headers.add(scope)
            for _, kind, value, unit, code, _ in _in_text(header):
                if kind == "quantity" and unit and alike(unit, "h"):
                    add(kind, value, unit, code, header + " rainfall duration", far, shown, f.place)
        if re.match(r"(?i)\s*(?:rev|issue)", header or "") and f.kind in ("cell", "text"):
            add("revision", f.value, None, None, near, far, shown, f.place)
        elif f.kind == "cell":
            add("quantity", f.value, f.unit, None, near, far, shown, f.place)
        elif f.kind in ("text", "reference"):
            for quote, kind, value, unit, code, at in _in_text(f.value):
                key = (str(f.place), at)
                if key not in done:
                    done.add(key)
                    if kind == "quantity" and unit is None:
                        unit = next((g.unit for g in reading.facts if g.place == f.place and g.value == value), None)
                    add(kind, value, unit, code, f"{near} ; {f.value}", far, shown, f.place)
    for m in _REVISION.finditer(Path(name).stem.replace("_", " ")):
        add("revision", m.group("v"), None, None, name, title, f"the file's name: {name}", {})
    return out


def _is_same(claim: dict, s: dict) -> bool:
    if claim["kind"] == "quantity":
        if s["unit"] is None or claim["unit"] is None:
            return same(claim["value"], None, s["value"], None)
        return same(claim["value"], claim["unit"], s["value"], s["unit"])
    return claim["value"].lower() == s["value"].lower()


def _comparable(claim: dict, s: dict) -> bool:
    if claim["kind"] != s["kind"] or claim["code"] != s["code"]:
        return False
    if claim["kind"] != "quantity":
        return claim["kind"] != "ratio" or ("/" in claim["value"]) == ("/" in s["value"])
    if claim["unit"] is None or s["unit"] is None:
        # A number with no unit printed is shown beside one that has one.
        return claim["unit"] == s["unit"] or claim["unit"] is not None
    return alike(claim["unit"], s["unit"]) or same(claim["value"], None, s["value"], None)


def _meet(a: set[str], b: set[str], weight) -> float:
    """The weight of the words the two share; "oper" and "operating" are one."""
    def one(x, y):
        short = min(len(x), len(y))
        return x == y or short >= 4 and x[:short] == y[:short]

    return sum(weight(x) for x in a if any(one(x, y) for y in b))


def survey(brief: Path, files: list[Path], limits: list[dict] | None = None) -> list[dict]:
    """Each claim of the brief, in the brief's order, with the statements of
    the files that say the same and those that say another."""
    told = read(brief)
    from .limits import collect
    if limits is not None:
        collect(told, limits)
    every = []
    for path in files:
        reading = read(path)
        every.extend(statements(reading))
        if limits is not None:
            collect(reading, limits)
    for s in every:
        s["w"] = _words(s["near"]), _words(s["far"]), _words(s["title"])
        s["items"] = _items(f"{s['near']} ; {s['far']}") or _items(s["title"])
    counts: dict[str, int] = {}
    for s in every:
        for w in s["w"][0] | s["w"][1]:
            counts[w] = counts.get(w, 0) + 1
    weight = lambda w: math.log(2 + len(every) / (1 + counts.get(w, 0)))
    whole = " ".join(line["text"] for line in told.lines)
    named: dict[str, set[str]] = {}
    for family, n in _items(whole):
        named.setdefault(family, set()).add(n)

    claims = []
    for text, place in _paragraphs(told):
        if text.startswith("#"):
            continue
        blank = _CODE_SPAN.sub(lambda m: " " * len(m.group(0)), text)
        for quote, kind, value, unit, code, at in sorted(_in_text(blank), key=lambda c: c[-1]):
            if _ORDER.match(blank[at + len(quote):]):
                continue
            clause, sentence = _around(blank, at)
            claims.append({"quote": quote, "kind": kind, "value": value, "unit": unit, "code": code,
                           "line": place(at).get("line"), "sentence": _around(text, at)[1].strip(),
                           "clause": clause})
    for s in (s for s in statements(told) if "table" in s["place"]):
        claims.append({"quote": f"{s['value']} {s['unit'] or ''}".strip(), "kind": s["kind"], "value": s["value"],
                       "unit": s["unit"], "code": s["code"], "line": s["place"].get("line"), "sentence": s["text"],
                       "clause": s["near"]})
    for claim in claims:
        near, far = _words(claim["clause"]), _words(claim["sentence"])
        own = _items(claim["sentence"])
        ranked, loose = [], []
        counted = _COUNT.fullmatch(claim["quote"]) and _words(claim["quote"].split()[-1])
        for s in every:
            if not _comparable(claim, s):
                continue
            if counted and not (counted <= s["w"][0] and s["value"].isdigit()):
                continue
            wanted = own | {(f, n) for f, ns in named.items() for n in ns if f not in {g for g, _ in own}}
            theirs = {i for i in s["items"] if i[0] in {f for f, _ in wanted}}
            # Another item of any family the brief names is not this one.
            if {f for f, _ in theirs} - {f for f, _ in theirs & wanted}:
                continue
            score = (_meet(near, s["w"][0], weight) + 0.4 * _meet(near, s["w"][1] - s["w"][0], weight)
                     + 0.3 * _meet(far - near, s["w"][0], weight) + 0.2 * _meet(near, s["w"][2], weight)
                     + (1.5 if theirs & own else 0))
            if claim["kind"] in ("edition", "named", "revision", "grade"):
                score += 1.0
            if claim["unit"] and s["unit"]:
                # One number in two units is a slip as often as a chance.
                score = score * 1.25 + (same(claim["value"], None, s["value"], None) and not _is_same(claim, s))
            if score > 0.8 or score > 0 and _is_same(claim, s):
                ranked.append((score, s))
            elif claim["unit"] and s["unit"]:
                loose.append((score, s))
        # A number of the claim's own kind before one with no unit, and among
        # those that fit as well the nearest.
        far_off = lambda s: apart(claim["value"], claim["unit"], s["value"], s["unit"])
        ranked.sort(key=lambda p: (bool(claim["unit"]) and not p[1]["unit"], -p[0], far_off(p[1])))
        best = max((score for score, _ in ranked), default=0)
        give = lambda s: {k: s[k] for k in ("value", "unit", "document", "revision", "place", "text")}
        claim["same"] = [give(s) for _, s in ranked if _is_same(claim, s)][:MOST_SAME]
        claim["others"] = [give(s) for score, s in ranked if not _is_same(claim, s) and score >= 0.4 * best][:MOST_OTHERS]
        for s in claim["same"] + claim["others"]:
            s["loose"] = False
        if not claim["same"] and claim["unit"]:
            # Nothing agrees. The nearest values of its kind may be of the
            # same thing under another name.
            loose.sort(key=lambda p: (-p[0], far_off(p[1])))
            claim["others"] += [give(s) | {"loose": True} for _, s in loose][:MOST_OTHERS - len(claim["others"])]
        del claim["clause"]
    # "Two beams" where no file counts beams is part of the order.
    return [c for c in claims if c["same"] or c["others"] or not _COUNT.fullmatch(c["quote"])]
