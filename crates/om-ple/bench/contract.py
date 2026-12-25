#!/usr/bin/env python3
"""Holds a deliverable to the brief's own words, as checks that run (FLOW-1).

    contract.py CONTRACT.json check OUT [INPUTS]   exit 1 and every fault
    contract.py CONTRACT.json plant OUT [INPUTS]   break a copy, one fault at a
                                                   time; exit 1 if one passes

CONTRACT.json is written from the brief before the work starts:

    {"files": {
       "a.csv":  {"type":"csv", "columns":[..], "key":[..], "rows_from":{"csv":"in/x.csv","columns":[..]},
                  "whole":[..], "number":[..], "one_of":{"col":[..]}, "sum":[["end","start","days"]],
                  "same_as":{"col":{"csv":"in/x.csv","key":[..],"column":".."}}},
       "b.json": {"type":"json", "has":["designer","items/*/size"], "one_of":{"items/*/kind":[..]}},
       "c.md":   {"type":"text", "words":200, "mentions":["..."]},
       "d.docx": {"type":"docx", "headings":[..], "mentions":[..]},
       "e.xlsx": {"type":"xlsx", "sheets":{"S":[..columns..]}, "formulas":"stored" | "live"}},
     "zip": "submission.zip",
     "programs": [{"id":"verify","run":["python3","work/verify.py"]}],
     "plants":   [{"breaks":"verify","file":"a.csv","row":0,"column":"start_day","value":"9999"}],
     "requirements": [{"id":"R1","text":"..","by":["a.csv","verify"]}
                      or {"id":"R2","text":"..","question":"..","answer":".."}]}

A program is run with the folder it is to judge as its last argument and exits
0 only when everything it knows holds. Column names are matched as written.
Provenance: written in this repository (packet FLOW-1, 2026-12-25).
"""

import csv
import io
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

PLACEHOLDER = re.compile(
    r"\b(?:TODO|TBD|TBC|FIXME|XXX+|lorem ipsum|placeholder|to be (?:confirmed|determined|completed)|insert \w+ here)\b"
    r"|\[(?:date|name|value|insert[^\]]*)\]|#(?:REF|VALUE|DIV/0|NAME|N/A|NUM)[!?]?", re.I)
PROGRAM_SECONDS = 600


def table(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    if not rows:
        raise ValueError("it has no header")
    for n, r in enumerate(rows[1:], 2):
        if len(r) != len(rows[0]):
            raise ValueError(f"row {n} has {len(r)} cells under {len(rows[0])} headings")
    return rows[0], [dict(zip(rows[0], (c.strip() for c in r))) for r in rows[1:]]


def as_number(text):
    try:
        x = float(text)
    except (TypeError, ValueError):
        return None
    return x if x - x == 0 else None


def key_of(row, columns):
    return "|".join(row.get(c, "") for c in columns)


def _csv(path, want, inputs):
    header, rows = table(path)
    bad = [f"no column {c}" for c in want.get("columns", []) if c not in header]
    bad += [f"column {c} is there twice" for c in sorted({c for c in header if header.count(c) > 1})]
    if bad:
        return bad
    if not rows:
        return ["it has no rows"]
    key = want.get("key", [])
    keys = [key_of(r, key) for r in rows]
    bad += [f"{k} is there twice" for k in sorted({k for k in keys if keys.count(k) > 1})] if key else []
    if "rows_from" in want:
        ref = want["rows_from"]
        wanted = {key_of(r, ref["columns"]) for r in table(inputs / ref["csv"])[1]}
        bad += [f"no row for {k}" for k in sorted(wanted - set(keys))]
        bad += [f"a row for {k}, which is not in {ref['csv']}" for k in sorted(set(keys) - wanted)]
    for r, k in zip(rows, keys):
        for c in want.get("columns", []):
            if not r[c] and c not in want.get("may_be_empty", []):
                bad.append(f"{k}: {c} is empty")
        for c in want.get("whole", []) + want.get("number", []):
            x = as_number(r[c])
            if x is None or (c in want.get("whole", []) and x != int(x)):
                bad.append(f"{k}: {c} is {r[c]!r}")
        for c, allowed in want.get("one_of", {}).items():
            if r[c] not in allowed:
                bad.append(f"{k}: {c} is {r[c]!r}, not one of {allowed}")
        for total, *parts in want.get("sum", []):
            xs = [as_number(r[c]) for c in (total, *parts)]
            if None in xs or abs(xs[0] - sum(xs[1:])) > 1e-9 * max(1, abs(xs[0])):
                bad.append(f"{k}: {total} is not {' + '.join(parts)}")
    for c, ref in want.get("same_as", {}).items():
        theirs = {key_of(r, ref["key"]): r[ref["column"]] for r in table(inputs / ref["csv"])[1]}
        for r, k in zip(rows, keys):
            a, b = r[c], theirs.get(k)
            if a != b and (as_number(a) is None or as_number(a) != as_number(b)):
                bad.append(f"{k}: {c} is {a!r}, {ref['csv']} has {b!r}")
    return bad


def _at(node, path):
    """Every value at `a/*/b`, with its own path; None where it is absent."""
    if not path:
        return [("", node)]
    head, rest = path[0], path[1:]
    if head == "*":
        items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else []
        found = [(f"/{k}{p}", v) for k, x in items for p, v in _at(x, rest)]
        return found or [("/*", None)]
    if not isinstance(node, dict) or head not in node:
        return [(f"/{head}", None)]
    return [(f"/{head}{p}", v) for p, v in _at(node[head], rest)]


def _json(path, want, inputs):
    data = json.loads(path.read_text(encoding="utf-8"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"{x} is not JSON")))
    bad = [f"{p} is missing" for w in want.get("has", []) for p, v in _at(data, w.split("/")) if v is None or v == ""]
    for where, allowed in want.get("one_of", {}).items():
        bad += [f"{p} is {v!r}, not one of {allowed}" for p, v in _at(data, where.split("/")) if v not in allowed]
    if "keys_from" in want:
        ref = want["keys_from"]
        wanted = {key_of(r, ref["columns"]) for r in table(inputs / ref["csv"])[1]}
        have = set(_at(data, ref["at"].split("/"))[0][1] or {})
        bad += [f"{ref['at']} has no {k}" for k in sorted(wanted - have)]
        bad += [f"{ref['at']} has {k}, which is not in {ref['csv']}" for k in sorted(have - wanted)]
    return bad


def _prose(text, want):
    bad = []
    n = len(text.split())
    if n < want.get("words", 1):
        bad.append(f"{n} words, fewer than {want.get('words', 1)}")
    low = " ".join(text.lower().split())
    return bad + [f"does not mention {m!r}" for m in want.get("mentions", []) if m.lower() not in low]


def _docx(path, want):
    import docx

    d = docx.Document(str(path))
    cells = [c.text for t in d.tables for r in t.rows for c in r.cells]
    heads = [p.text.strip() for p in d.paragraphs if p.style.name.lower().startswith(("heading", "title"))]
    text = "\n".join([p.text for p in d.paragraphs] + cells)
    return _prose(text, want) + [f"no heading {h!r}" for h in want.get("headings", []) if h not in heads], text


def _xlsx(path, want):
    import openpyxl

    live, stored = openpyxl.load_workbook(path), openpyxl.load_workbook(path, data_only=True)
    bad, text = [], []
    for sheet, columns in want.get("sheets", {}).items():
        if sheet not in live.sheetnames:
            bad.append(f"no sheet {sheet!r}")
            continue
        head = [str(c.value).strip() for c in next(live[sheet].iter_rows(max_row=1)) if c.value is not None]
        bad += [f"{sheet}: no column {c!r}" for c in columns if c not in head]
    formulas = 0
    for ws in live:
        for row in ws.iter_rows():
            for c in row:
                if c.data_type == "f":
                    formulas += 1
                    if stored[ws.title][c.coordinate].value is None:
                        bad.append(f"{ws.title}!{c.coordinate}: a formula with no stored value")
                elif isinstance(c.value, str):
                    text.append(c.value)
                if c.data_type == "e" or stored[ws.title][c.coordinate].data_type == "e":
                    bad.append(f"{ws.title}!{c.coordinate}: an error value")
    if want.get("formulas") == "live" and not formulas:
        bad.append("no live formula")
    if want.get("formulas") == "stored" and formulas:
        bad.append(f"{formulas} formulas where stored values are asked for")
    return bad, "\n".join(text)


def check_file(path, want, inputs):
    if not path.is_file():
        return ["it is not there"]
    kind = want["type"]
    try:
        if kind in ("csv", "json", "text"):
            text = path.read_text(encoding="utf-8-sig")
            bad = (_csv(path, want, inputs) if kind == "csv" else _json(path, want, inputs)
                   if kind == "json" else _prose(text, want))
        elif kind == "docx":
            bad, text = _docx(path, want)
        elif kind == "xlsx":
            bad, text = _xlsx(path, want)
        elif kind == "any":
            return [] if path.stat().st_size else ["it is empty"]
        else:
            return [f"the contract's type {kind!r} is not known"]
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
        return [f"it cannot be read: {type(e).__name__}: {e}"]
    m = PLACEHOLDER.search(text)
    return bad + ([f"it still holds {m.group(0)!r}"] if m else [])


def check_zip(out, name, files):
    path = out / name
    if not path.is_file():
        return [f"{name}: it is not there"]
    try:
        with zipfile.ZipFile(path) as z:
            held = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    except zipfile.BadZipFile as e:
        return [f"{name}: {e}"]
    bad = [f"{name}: holds {n}, which was not asked for" for n in sorted(set(held) - set(files))]
    for f in files:
        if f not in held:
            bad.append(f"{name}: does not hold {f}")
        elif (out / f).is_file() and held[f] != (out / f).read_bytes():
            bad.append(f"{name}: its {f} is not the one beside it (stale)")
    return bad


def pack(out, contract):
    """Writes the archive again: names in order, a fixed date, the same bytes each time."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(contract["files"]):
            info = zipfile.ZipInfo(f, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (out / f).read_bytes())
    (out / contract["zip"]).write_bytes(buffer.getvalue())


def run_program(program, out):
    try:
        p = subprocess.run([*program["run"], str(out)], capture_output=True, text=True, timeout=PROGRAM_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as e:
        return [f"{program['id']}: {e}"]
    if p.returncode == 0:
        return []
    said = (p.stdout + p.stderr).strip().splitlines() or [f"exit {p.returncode}"]
    return [f"{program['id']}: {line}" for line in said[-200:]]


def check(contract, out, inputs, programs=True):
    out, inputs = pathlib.Path(out), pathlib.Path(inputs)
    bad = [f"{name}: {b}" for name, want in contract["files"].items() for b in check_file(out / name, want, inputs)]
    if contract.get("zip"):
        bad += check_zip(out, contract["zip"], list(contract["files"]))
    known = set(contract["files"]) | {p["id"] for p in contract.get("programs", [])}
    ids = [r["id"] for r in contract.get("requirements", [])]
    bad += [f"requirement {i} is there twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for r in contract.get("requirements", []):
        if r.get("question"):
            if not str(r.get("answer", "")).strip():
                bad.append(f"requirement {r['id']}: its question has no answer")
        elif not r.get("by") or set(r["by"]) - known:
            bad.append(f"requirement {r['id']}: no check that runs answers for it")
    if programs:
        for p in contract.get("programs", []):
            bad += run_program(p, out)
    return bad


def _faults(contract, out):
    """(what is broken, a function that breaks it in a copy, the program that must see it or None)"""
    def edit_rows(name, change):
        def go(to):
            header, rows = table(to / name)
            change(rows)
            with open(to / name, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, header)
                w.writeheader()
                w.writerows(rows)
        return go

    def cell(name, row, column, value):
        def change(rows):
            for i, r in enumerate(rows):
                if i == row or (isinstance(row, dict) and all(r[k] == v for k, v in row.items())):
                    r[column] = value
                    return
            raise ValueError(f"the plant names no row of {name}: {row}")
        return edit_rows(name, change)

    for name, want in contract["files"].items():
        yield f"{name} deleted", lambda to, n=name: (to / n).unlink(), None
        yield f"{name} emptied", lambda to, n=name: (to / n).write_bytes(b""), None
        if want["type"] == "csv":
            if "rows_from" in want:
                yield f"{name}: last row dropped", edit_rows(name, lambda rows: rows.pop()), None
            if want.get("key"):
                yield f"{name}: first row twice", edit_rows(name, lambda rows: rows.append(dict(rows[0]))), None
            for c in want.get("whole", []):
                yield f"{name}: {c} made 1.5", cell(name, 0, c, "1.5"), None
            for c in list(want.get("number", [])) + list(want.get("same_as", {})) + list(want.get("one_of", {})):
                yield f"{name}: {c} made a word", cell(name, 0, c, "abc"), None
        if want["type"] == "json" and want.get("has"):
            def drop(to, n=name, where=want["has"][-1].split("/")):
                data = json.loads((to / n).read_text(encoding="utf-8"))
                node = data
                for k in where[:-1]:
                    node = node[next(iter(node)) if k == "*" else k]
                del node[where[-1]]
                (to / n).write_text(json.dumps(data), encoding="utf-8")
            yield f"{name}: {want['has'][-1]} taken out", drop, None
        if want["type"] == "text":
            yield f"{name}: a placeholder", lambda to, n=name: (to / n).write_text(
                (to / n).read_text(encoding="utf-8") + "\nTBD\n", encoding="utf-8"), None
    if contract.get("zip"):
        first = sorted(contract["files"])[0]
        yield "the archive left stale", lambda to: (to / first).write_bytes((to / first).read_bytes() + b"\n"), "zip"
    for p in contract.get("plants", []):
        if "at" in p:
            def change(to, p=p):
                data = json.loads((to / p["file"]).read_text(encoding="utf-8"))
                node = data
                *path, last = p["at"].split("/")
                for k in path:
                    node = node[k]
                node[last] = p["value"]
                (to / p["file"]).write_text(json.dumps(data), encoding="utf-8")
            yield f"{p['file']}: {p['at']} = {p['value']}", change, p["breaks"]
        else:
            yield (f"{p['file']}: {p['column']} of row {p['row']} = {p['value']}",
                   cell(p["file"], p["row"], p["column"], str(p["value"])), p["breaks"])


def plant(contract, out, inputs):
    """Faults that got through, and how many were tried."""
    programs = {p["id"]: p for p in contract.get("programs", [])}
    through, tried = [], 0
    planted = {p["breaks"] for p in contract.get("plants", [])}
    through += [f"program {i} has never been seen to fail: no plant breaks it" for i in programs if i not in planted]
    for what, breaks, seen_by in _faults(contract, out):
        tried += 1
        with tempfile.TemporaryDirectory() as t:
            to = pathlib.Path(t) / "out"
            shutil.copytree(out, to)
            breaks(to)
            if seen_by in programs:
                caught = run_program(programs[seen_by], to)
            else:
                if contract.get("zip") and seen_by != "zip" and all((to / f).is_file() for f in contract["files"]):
                    pack(to, contract)
                caught = check(contract, to, inputs, programs=False)
        if not caught:
            through.append(what)
    return through, tried


def main(argv):
    if len(argv) not in (3, 4) or argv[1] not in ("check", "plant", "pack"):
        print(__doc__, file=sys.stderr)
        return 2
    contract = json.loads(pathlib.Path(argv[0]).read_text(encoding="utf-8"))
    out, inputs = pathlib.Path(argv[2]), pathlib.Path(argv[3] if len(argv) == 4 else ".")
    if argv[1] == "pack":
        pack(out, contract)
        return 0
    if argv[1] == "check":
        bad = check(contract, out, inputs)
        print("\n".join(bad) if bad else "the contract holds")
        return 1 if bad else 0
    if check(contract, out, inputs):
        print("refused: the package fails before anything is planted; run check first")
        return 1
    through, tried = plant(contract, out, inputs)
    print("\n".join(f"NOT SEEN: {x}" for x in through))
    print(f"{tried} faults planted, {len(through)} not seen")
    return 1 if through else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
