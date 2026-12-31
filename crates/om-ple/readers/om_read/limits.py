"""Propose bounds from reader text. No candidate establishes authority.

Provenance: written here for PLE. Keep the line and location for review,
including qualifications and revisions that a comparison alone cannot show.
"""

import re
from pathlib import Path

from .facts import Reading, UNIT
from .units import spell

MAX_TOTAL = 96
MAX_DOCUMENT = 16
# Bound work per line. Avoid abbreviating a fraction, identifier or compound unit.
_N = r"[-+−]?(?:[0-9]{1,24}(?:\.[0-9]{1,24})?|\.[0-9]{1,24})"
_OPS = {
    "at least": ">=", "no less than": ">=", "not less than": ">=",
    "no greater than": "<=", "not greater than": "<=",
    "not to be less than": ">=", "not to be greater than": "<=",
    "not to exceed": "<=", "at most": "<=", "no more than": "<=", "not more than": "<=",
    "may not exceed": "<=", "limited to": "<=", "upper limit is": "<=",
    "lower limit is": ">=", "maximum of": "<=", "minimum of": ">=",
    "maximum is": "<=", "minimum is": ">=", "must stay above": ">",
    "must stay below": "<", "must finish within": "<=",
    "shall not exceed": "<=", "must not exceed": "<=",
    "less than": "<", "greater than": ">", "more than": ">",
    "≥": ">=", "≤": "<=", ">=": ">=", "<=": "<=", "<": "<", ">": ">",
}
_WORDS = "|".join(re.escape(k) for k in _OPS if k[0].isalpha())
_PATTERN = re.compile(
    rf"(?:(?P<op>\b(?i:{_WORDS})\b|(?<![<>=!])[<>]=?|[≤≥])\s*(?P<bound>{_N})"
    rf"|\b(?i:between)\s+(?P<lo>{_N})\s+(?i:and)\s+(?P<hi>{_N})"
    rf"|(?<![\w.,/+−-])(?P<center>{_N})\s*(?:±|\+/-)\s*(?P<width>{_N}))"
    rf"\s*(?P<unit>{UNIT})(?![\w/²³^·*%-])"
)
_UNSAFE = re.compile(r"\b(?:unless|except|if|or|example|superseded|obsolete|previously|formerly|draft|when)\b", re.I)


def collect(reading: Reading, out: list[dict]) -> None:
    """Use only the lines already decoded by the survey. No second file read."""
    stop = min(MAX_TOTAL, len(out) + MAX_DOCUMENT)
    for line in reading.lines:
        if len(out) >= stop:
            return
        text = line["text"]
        if len(text) > 512 or _UNSAFE.search(text) or not any(c.isdigit() for c in text):
            continue
        for match in _PATTERN.finditer(text):
            if len(out) >= stop:
                return
            left, right = text[:match.start()], text[match.end():]
            if re.search(r"\b(?:not|never|without|no|neither)\b|n['’]t\b", left, re.I):
                continue
            if match["center"] and (re.search(r"[<>≤≥=]\s*$", left) or match["unit"] in ("%", "percent")):
                continue
            if (match["unit"] == "in" and re.match(r"\s+[A-Za-z]", right)
                    and not re.match(r"\s+(?:deep|wide|long|high|thick|tall)\b", right, re.I)):
                continue
            if re.search(r"\d\s*$", left) and match["op"] and match["op"][0] in "<>≥≤":
                continue
            if re.match(r"\s*(?:/|±|\+/-|[<>≤≥]|per\b|[×*])", right, re.I):
                continue
            unit = spell(match["unit"])
            if not unit or " " in unit:
                continue
            if match["op"]:
                test = f'{_OPS[match["op"].lower()]} {match["bound"]}'
            elif match["lo"]:
                test = f'between {match["lo"]} {match["hi"]}'
            else:
                test = f'== {match["center"]} +/- {match["width"]}'
            out.append(dict(document=Path(reading.document).name, place=line["place"],
                            text=text, quote=match[0], rule=test.replace("−", "-") + " " + unit))
