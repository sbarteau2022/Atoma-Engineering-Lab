#!/usr/bin/env python3
"""Reads a task's documents into facts, one JSON object a line (FLOW-1).

    facts.py read DIR OUT.jsonl      every file under DIR
    facts.py take DIR OUT.jsonl READING.json...   put in what om_read read
    facts.py check OUT.jsonl         is this file in the form below
    facts.py report OUT.jsonl        documents, marks, unread, disagreements
    facts.py find OUT.jsonl WORD...  the facts whose text holds every word

The form every reader writes, whatever it reads:

    {"kind":"doc","doc","sha256","bytes","type","marks":[..],"look":[..]}
    {"kind":"fact","id","doc","place","subject","name","value","unit","text"}
    {"kind":"unread","doc","place","why"}

`value` is the characters of the source, never a converted number. `place` is
where a person would look: a line, a sheet and cell, a page, a drawing entity.
`marks` come from the file's name or title only. `look` holds lines that speak
of revisions or force; which document governs is ruled by whoever reads them,
because a document in force also says that another one is not.
What cannot be read is an `unread` line. Nothing is dropped in silence.

Runs in the task's container: Python 3 standard library only.
Provenance: written in this repository (packet FLOW-1, 2026-12-25).
"""

import csv
import hashlib
import json
import pathlib
import re
import sys

FORM = {
    "doc": ("doc", "sha256", "bytes", "type", "marks", "look"),
    "fact": ("id", "doc", "place", "subject", "name", "value", "unit", "text"),
    "unread": ("doc", "place", "why"),
    "duty": ("id", "doc", "place", "clause", "above", "text"),
}
MARK = re.compile(
    r"supersed\w*|withdrawn|cancell?ed|void|obsolete|not[ _-]in[ _-]force"
    r"|other[ _-]scope|out[ _-]of[ _-]scope|for[ _-]reference[ _-]only|draft",
    re.I,
)
UNITS = (
    "sf cf cy sy ft in yd mi mm cm m km lb lbf kip kips psf psi ksi pcf kn kpa mpa "
    "kv v a ka kw kva kvar mva w kwh ohm hz db dba gpm cfm fps mph gal btu ton tons "
    "days day hours hour hr min sec s pct percent usd degf degc f c units ratio deg"
).split()
HEADER_UNIT = re.compile(r"(?:_|\s|\()(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")\)?$", re.I)
WORDS = "two three four five six seven eight nine ten eleven twelve".split()
NUMBER = re.compile(
    r"(?<![\w.])([-+−]?\d+[ -]\d+[⁄/]\d+|[-+−]?\d[\d,]*(?:\.\d+)?(?:\s*[⁄/]\s*\d+)?|\b(?:" + "|".join(WORDS) + r")\b)"
    r"(?:\*\*)?[ -]*(%|°\s?[FC]|[A-Za-z][A-Za-z²³/]*(?: per [a-z]+(?: [a-z]+)?)?)?"
)
# "91⁄2": print has 9 with a small 1/2 beside it, and the copy lost the space.
RUN_TOGETHER = re.compile(r"(\d+)(\d)[⁄/](2|4|8|16|32)")
BINDS = re.compile(r"\b(shall|must|may not|not exceed|no (?:more|less|fewer|greater) than|at (?:least|most)"
                   r"|prohibited|not (?:be )?(?:permitted|allowed))\b", re.I)
CLAUSE = re.compile(r"^\W{0,3}(\d+(?:\.\d+)+|§\s*[\d.]+|\(\w{1,4}\)(?:\s?\(\w{1,4}\))*|(?:Section|Article|Clause)\s+[\w.-]+)", re.I)


def number(text):
    """The number a cell holds, or None. For comparison only."""
    from fractions import Fraction

    t = text.strip().replace(",", "").replace("−", "-").lstrip("$")
    if RUN_TOGETHER.fullmatch(t):
        return None
    t = t.replace("⁄", "/")
    mixed = re.fullmatch(r"(-?)(\d+)[ -](\d+/\d+)", t)
    try:
        if mixed:
            return (Fraction(mixed[2]) + Fraction(mixed[3])) * (-1 if mixed[1] else 1)
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def decoded(data):
    if b"\0" in data[:4096]:
        raise ValueError("binary content")
    for code in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(code), code
        except UnicodeDecodeError:
            pass
    raise ValueError("neither UTF-8 nor Windows-1252")


def read_table(doc, text, out):
    lines = text.splitlines()
    if not lines:
        out.append({"kind": "unread", "doc": doc, "place": "file", "why": "empty"})
        return
    delimiter = max(",;\t|", key=lines[0].count)
    rows = csv.reader(text.splitlines(keepends=True), delimiter=delimiter)
    header = None
    while True:
        first = rows.line_num + 1
        try:
            row = next(rows)
        except StopIteration:
            return
        except csv.Error as e:
            out.append({"kind": "unread", "doc": doc, "place": f"line {first}", "why": str(e)})
            continue
        if not any(c.strip() for c in row):
            continue
        if header is None:
            header = [c.strip() for c in row]
            if len(set(header)) != len(header) or "" in header:
                out.append({"kind": "unread", "doc": doc, "place": f"line {first}",
                            "why": f"header has an empty or repeated name: {header}"})
                header = [h or f"column{i}" for i, h in enumerate(header)]
                header = [h if header.index(h) == i else f"{h}#{i}" for i, h in enumerate(header)]
            continue
        if len(row) != len(header):
            out.append({"kind": "unread", "doc": doc, "place": f"line {first}",
                        "why": f"{len(row)} cells under {len(header)} headings: {row}"})
            continue
        cells = dict(zip(header, (c.strip() for c in row)))
        for name, value in cells.items():
            unit = HEADER_UNIT.search(name)
            unit = unit.group(1).lower() if unit else ""
            if not unit and name.lower() in ("value", "quantity"):
                unit = cells.get("unit", "")
            out.append({"kind": "fact", "id": f"{doc}#L{first}.{name}", "doc": doc,
                        "place": f"line {first}, {name}", "subject": row[0].strip(),
                        "name": name, "value": value, "unit": unit, "text": delimiter.join(row)})


def sentences(text):
    """Cut after a full stop that a capital or a bracket follows; `e.g.` and `No.` stay whole."""
    cut = re.split(r"(?<=[a-z0-9)\]][.;])\s+(?=[A-Z(\[])", text)
    return [x.strip() for x in cut if x.strip()]


def read_prose(doc, text, out):
    clause, start, block, above = "", 1, [], []

    def flush():
        joined = " ".join(b.strip() for b in block)
        for n, m in enumerate(NUMBER.finditer(joined)):
            at = max(joined.rfind(". ", 0, m.start()) + 2, 0) if ". " in joined[: m.start()] else 0
            end = joined.find(". ", m.end())
            out.append({"kind": "fact", "id": f"{doc}#L{start}.{n}", "doc": doc,
                        "place": f"line {start}" + (f", {clause}" if clause else ""),
                        "subject": clause, "name": "", "value": m.group(1),
                        "unit": (m.group(2) or "").strip(),
                        "text": joined[at : end + 1 if end >= 0 else len(joined)]})
            run = RUN_TOGETHER.fullmatch(re.sub(r"\s*([⁄/])\s*", r"\1", m.group(1)))
            if run:
                out.append({"kind": "unread", "doc": doc, "place": f"line {start}, {m.group(1)}",
                            "why": f"{run[1]} {run[2]}/{run[3]} with the space lost, or a fraction? "
                                   f"Settle it and put the value in rulings.json `readings` under {doc}#L{start}.{n}"})
        for n, said in enumerate(sentences(joined)):
            if BINDS.search(said) and not said.startswith("#"):
                out.append({"kind": "duty", "id": f"{doc}#L{start}.d{n}", "doc": doc,
                            "place": f"line {start}" + (f", {clause}" if clause else ""), "clause": clause,
                            "above": " ".join(above)[-400:], "text": said})
                above.clear()
            else:
                above.append(said)

    for i, line in enumerate(text.splitlines(), 1):
        new = CLAUSE.match(line)
        if not line.strip() or new or line.startswith("#"):
            flush()
            block, start = [], i
            if new:
                clause = new.group(1)
            elif line.startswith("#"):
                clause = line.strip("# ").strip()[:80]
        if not block:
            start = i
        block.append(line)
    flush()


def read_json(doc, text, out):
    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, path + [str(k)])
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, path + [str(i)])
        else:
            place = "/" + "/".join(path)
            out.append({"kind": "fact", "id": f"{doc}#{place}", "doc": doc, "place": place,
                        "subject": "/".join(path[:-1]), "name": path[-1] if path else "",
                        "value": "" if node is None else str(node), "unit": "", "text": f"{place} = {node}"})

    walk(json.loads(text, parse_float=str, parse_int=str), [])


READERS = {".csv": read_table, ".tsv": read_table, ".md": read_prose, ".txt": read_prose,
           ".json": read_json}


def read(root):
    root = pathlib.Path(root)
    out = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
        doc = path.relative_to(root).as_posix()
        if path.is_symlink():
            out.append({"kind": "unread", "doc": doc, "place": "file", "why": "a link; not followed"})
            continue
        data = path.read_bytes()
        about = {"kind": "doc", "doc": doc, "sha256": hashlib.sha256(data).hexdigest(),
                 "bytes": len(data), "type": path.suffix.lower(), "marks": [], "look": []}
        out.append(about)
        about["marks"] = sorted({m.group(0).lower() for m in MARK.finditer(path.stem.replace("_", " "))})
        reader = READERS.get(about["type"])
        if reader is None:
            out.append({"kind": "unread", "doc": doc, "place": "file",
                        "why": f"no reader here for {about['type'] or 'a file without an ending'}"})
            continue
        try:
            text, code = decoded(data)
            if code != "utf-8-sig":
                about["look"].append(f"read as {code}, not UTF-8")
            lines = text.splitlines()
            title = next((x for x in lines if x.strip()), "")
            if about["type"] in (".md", ".txt"):
                about["marks"] = sorted(set(about["marks"]) | {m.group(0).lower() for m in MARK.finditer(title)})
                about["look"] += [f"line {i}: {x.strip()}" for i, x in enumerate(lines[:40], 1)
                                  if MARK.search(x) or re.search(r"\brevision\b|\bgoverns?\b", x, re.I)]
            reader(doc, text, out)
        except (ValueError, RecursionError) as e:
            out.append({"kind": "unread", "doc": doc, "place": "file", "why": f"{e}"})
    return out


def take(root, records, readings):
    """Puts readings of `om_read` (crates/om-ple/readers: PDF, XLSX, DOCX, DXF,
    EML) in the place of this file's `no reader` lines. A reading of other
    bytes than the document has now is refused."""
    root = pathlib.Path(root).resolve()
    docs = {r["doc"]: r for r in records if r["kind"] == "doc"}
    for reading in readings:
        doc = pathlib.Path(reading["document"]).resolve().relative_to(root).as_posix()
        if doc not in docs:
            raise ValueError(f"{doc} is not among the documents read")
        if docs[doc]["sha256"] != reading["sha256"]:
            raise ValueError(f"{doc} was read from other bytes")
        records = [r for r in records if r["kind"] == "doc" or r["doc"] != doc]
        look = [f"{place(h.get('place'))}: {h.get('text') or h.get('value') or h}" if isinstance(h, dict) else str(h)
                for h in reading.get("revision_hints", [])]
        docs[doc]["look"] = sorted(set(docs[doc]["look"]) | set(look))
        for n, f in enumerate(reading["facts"]):
            at = f.get("place") or {}
            value, text = str(f["value"]), f.get("source_text") or ""
            records.append({"kind": "fact", "id": f"{doc}#{n}", "doc": doc, "place": place(at),
                            "subject": str(at.get("row_label") or ""),
                            "name": str(at.get("column_header") or at.get("header") or ""), "value": value,
                            "unit": f.get("unit") or "", "text": text if value in text else f"{value} | {text}"})
        said = dict.fromkeys(x for r in records if r["kind"] == "fact" and r["doc"] == doc for x in sentences(r["text"]))
        for n, text in enumerate(x for x in said if BINDS.search(x)):
            records.append({"kind": "duty", "id": f"{doc}#d{n}", "doc": doc, "place": "text", "clause": "",
                            "above": "", "text": text})
        for u in reading["unread"]:
            records.append({"kind": "unread", "doc": doc, "place": place(u["place"]), "why": u["reason"]})
    return records


def place(at):
    if not isinstance(at, dict):
        return str(at)
    return ", ".join(f"{k} {v}" for k, v in at.items() if v not in (None, "")) or "file"


def write(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def faults(records):
    """What is wrong with the form of a facts file; empty when nothing is."""
    bad, ids, docs = [], set(), set()
    for n, r in enumerate(records, 1):
        want = FORM.get(r.get("kind"))
        if want is None:
            bad.append(f"line {n}: kind {r.get('kind')!r}")
            continue
        missing = [k for k in want if k not in r]
        if missing:
            bad.append(f"line {n}: no {', '.join(missing)}")
            continue
        if r["kind"] == "doc":
            docs.add(r["doc"])
        elif r["doc"] not in docs:
            bad.append(f"line {n}: {r['doc']} has no doc line before it")
        if r["kind"] in ("fact", "duty"):
            if r["id"] in ids:
                bad.append(f"line {n}: id {r['id']} is there twice")
            ids.add(r["id"])
        if r["kind"] == "fact":
            if not isinstance(r["value"], str):
                bad.append(f"line {n}: value is not the source's characters")
            elif r["value"] and r["value"] not in r["text"]:
                bad.append(f"line {n}: value {r['value']!r} is not in its own text")
    return bad


def disagreements(records):
    """One subject and name with different values in two documents."""
    seen = {}
    for r in records:
        if r["kind"] == "fact" and r["name"] and r["subject"] and r["name"] != r["subject"]:
            seen.setdefault((r["subject"], r["name"]), []).append(r)
    found = []
    for facts in seen.values():
        if len({f["doc"] for f in facts}) < 2:
            continue
        values = {number(f["value"]) if number(f["value"]) is not None else f["value"] for f in facts}
        if len(values) > 1:
            found.append(facts)
    return found


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def report(records):
    docs = [r for r in records if r["kind"] == "doc"]
    count = {}
    for r in records:
        count[r["doc"], r["kind"]] = count.get((r["doc"], r["kind"]), 0) + 1
    print(f"{len(docs)} documents")
    for d in docs:
        n = count.get((d["doc"], "fact"), 0)
        duties = count.get((d["doc"], "duty"), 0)
        print(f"  {d['doc']}: {n} facts" + (f", {duties} duties" if duties else "") + (f"  MARKED {', '.join(d['marks'])}" if d["marks"] else ""))
        for x in d["look"]:
            print(f"      look: {x}")
    unread = [r for r in records if r["kind"] == "unread"]
    print(f"{len(unread)} unread")
    for r in unread:
        print(f"  {r['doc']} {r['place']}: {r['why']}")
    pairs = {}
    for facts in disagreements(records):
        pairs.setdefault((" / ".join(sorted({f["doc"] for f in facts})), facts[0]["name"]), []).append(facts)
    print(f"{sum(map(len, pairs.values()))} disagreements between documents")
    for (docs, name), groups in sorted(pairs.items()):
        f = groups[0]
        print(f"  {docs}: {name}, {len(groups)} subjects; {f[0]['subject']}: "
              + "; ".join(f"{x['value'] or 'empty'} ({x['doc']} {x['place']})" for x in f[:4]))


def main(argv):
    if len(argv) == 3 and argv[0] == "read":
        records = read(argv[1])
        write(records, argv[2])
        report(records)
        return 0
    if len(argv) >= 4 and argv[0] == "take":
        readings = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in argv[3:]]
        records = take(argv[1], load(argv[2]), readings)
        write(records, argv[2])
        report(records)
        return 0
    if len(argv) == 2 and argv[0] == "check":
        bad = faults(load(argv[1]))
        print("\n".join(bad) if bad else "the form holds")
        return 1 if bad else 0
    if len(argv) == 2 and argv[0] == "report":
        report(load(argv[1]))
        return 0
    if len(argv) >= 3 and argv[0] == "find":
        hits = [r for r in load(argv[1]) if r["kind"] == "fact"
                and all(w.lower() in f"{r['id']} {r['text']}".lower() for w in argv[2:])]
        for r in hits[:60]:
            print(f"{r['id']}\n    {r['value']} {r['unit']}  | {r['text'][:240]}")
        print(f"{len(hits)} facts")
        return 0 if hits else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
