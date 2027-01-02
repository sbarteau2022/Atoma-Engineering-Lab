"""Advice on the rows of a requirements register, in the task container.

Reads the tables of an .xlsx, a .csv or a .zip of these that have a column for
the document, one for the clause and one for the value, and names the rows
another reader could not look up as they stand. It knows nothing of any task:
whether a row is right, or one is missing, it cannot tell.

Provenance: written in this repository for om-ple, 2027-01-02.
"""
import csv
import io
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

MOST_BYTES, MOST_ROWS, MOST_SAID = 16 << 20, 2000, 24
N = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def words(node):
    return "".join(t.text or "" for t in node.iter(N + "t"))


def column(ref):
    n = 0
    for c in re.match(r"[A-Z]*", ref or "").group():
        n = n * 26 + ord(c) - 64
    return n - 1


def part(z, name):
    if z.getinfo(name).file_size > MOST_BYTES:
        raise ValueError("too large")
    return z.read(name)


def xlsx(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            shared = [words(s) for s in ET.fromstring(part(z, "xl/sharedStrings.xml")).iter(N + "si")]
        for name in sorted(n for n in names if re.fullmatch(r"xl/worksheets/[^/]+\.xml", n)):
            rows = []
            for row in ET.fromstring(part(z, name)).iter(N + "row"):
                cells = {}
                for at, c in enumerate(row.iter(N + "c")):
                    v = c.find(N + "v")
                    text = words(c) if c.get("t") == "inlineStr" else (v.text or "" if v is not None else "")
                    if c.get("t") == "s" and text:
                        text = shared[int(text)]
                    cells[column(c.get("r")) if c.get("r") else at] = text.strip()
                rows.append([cells.get(i, "") for i in range(max(cells, default=-1) + 1)])
                if len(rows) > MOST_ROWS:
                    break
            yield rows


def tables(name, data, depth=0):
    low = name.lower()
    if low.endswith(".xlsx"):
        for rows in xlsx(data):
            yield name, rows
    elif low.endswith(".csv"):
        yield name, [[c.strip() for c in r] for _, r in zip(range(MOST_ROWS), csv.reader(io.StringIO(data.decode("utf-8-sig", "replace"))))]
    elif low.endswith(".zip") and depth == 0:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.infolist():
                if m.file_size <= MOST_BYTES and m.filename.lower().endswith((".xlsx", ".csv")):
                    yield from tables(m.filename, z.read(m), 1)


def heads(rows):
    """The heading row and the columns of document, clause and value, if it is a register."""
    for at, row in enumerate(rows[:10]):
        low = [c.lower() for c in row]
        find = lambda *keys: next((i for i, c in enumerate(low) if len(c) < 40 and any(k in c for k in keys)), None)
        doc, clause, value = find("document", "source"), find("clause"), find("value")
        if None not in (doc, clause, value) and len({doc, clause, value}) == 3:
            return at, doc, clause, value
    return None


def advice(doc, clause, value):
    if not doc or not clause or not value:
        yield "give the document, the clause and the value"
        return
    if ";" in doc or ";" in clause:
        yield "more than one source in a row; give each document a row of its own, with its own clause"
    for share in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|per ?cent)", value, re.I):
        part = float(share) / 100
        if not any(abs(float(n) - part) < 1e-9 for n in re.findall(r"\d*\.\d+|\d+", value)):
            yield f"{share} % is not also written as the fraction {part:g}"
            break
    if re.search(r"\btable\b", clause, re.I) and not re.search(r"\btable\b", value, re.I):
        yield "the source is a table; name it in the value too, beside the numbers taken from it"
    elif not re.search(r"\d", value) and re.search(r"\d\s*$|eq", clause, re.I) and len(value.split()) > 6:
        yield "the value is a sentence; begin with the number, limit or name the clause sets"


def plain(text):
    return re.sub(r"\.(?= |$)|(?<![0-9])\.(?![0-9])", "", re.sub(r"[^a-z0-9.]+", " ", re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.lower()))).strip()


def has(row, document, value):
    """Whether a row gives this value from this document, loosely: the first long word of its file name is enough."""
    doc, _, val = map(plain, row)
    stem = plain(re.sub(r"\.[A-Za-z0-9]{1,5}$", "", document.rsplit("/", 1)[-1]))
    marks = [w for w in stem.split() if len(w) > 2 or w.isdigit()]
    named = document == "brief" or not marks or any(w in doc.split() for w in marks)
    return named and f" {plain(value)} " in f" {val} "


def main():
    said, more = 0, 0
    # The constraints on file, each [id, document, value]; none is a register's own affair.
    held, rows_seen = json.loads(sys.argv[1]), []
    for path in sys.argv[2:]:
        try:
            with open(path, "rb") as f:
                data = f.read((64 << 20) + 1)
            for name, rows in tables(path, data):
                found = heads(rows)
                if not found:
                    continue
                at, *cols = found
                for n, row in enumerate(rows[at + 1:], at + 2):
                    if not any(row):
                        continue
                    cells = [row[c] if c < len(row) else "" for c in cols]
                    rows_seen.append(cells)
                    for why in advice(*cells):
                        if said < MOST_SAID:
                            print(f"{name.rsplit('/', 1)[-1]} row {n}: {why}")
                        else:
                            more += 1
                        said += 1
        except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile, ET.ParseError):
            continue
    if more:
        print(f"and {more} more of these")
    absent = [i for i, document, value in held if not any(has(r, document, value) for r in rows_seen)]
    if rows_seen and absent:
        print(f"no row seems to give these constraints on file, by document and value: {', '.join(absent)}")


if __name__ == "__main__":
    main()
