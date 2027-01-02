#!/usr/bin/env python3
"""The passages of om-ple's engineering library, from public documents (LIB-2).

    python3 scripts/ple/library_build.py DOCUMENTS

DOCUMENTS is a folder outside git that holds the files named in
crates/om-ple/library/sources.json, as their publishers give them. Each is held
to the SHA-256 written there; `--record` writes the hashes of new files down.
The text of every page is cut into passages and written, with the practice notes
of crates/om-ple/library/practice.txt, to crates/om-ple/library/passages.jsonl.z
(zlib). `om-ple library PASSAGES FOLDER` makes the search index from that file.

Only works of the United States government are taken, and of these no passage
that carries a notice of another owner's rights. A passage is the page's own text, never a summary, so
what a model is shown can be looked up. Nothing of any task is in the library.

Provenance: written in this repository (2027-01-02).
"""

import argparse
import collections
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib

HERE = pathlib.Path(__file__).resolve().parents[2] / "crates" / "om-ple" / "library"
MOST, LEAST = 1800, 160
# A document may hold another owner's figure or text and say so where it stands:
# such a passage is left out, as is the notice itself.
RIGHTS = re.compile(r"copyright|\u00a9|all rights reserved|(?:by|with|written) permission|permission of|courtesy\b|adapted from", re.I)


def tidy(text):
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return [line for line in lines if line]


def contents(lines):
    """A page of a table of contents: most lines end in dots and a number."""
    return sum(bool(re.search(r"\.{4,}\s*\S{1,8}$", line)) for line in lines) > len(lines) / 3


def pieces(lines):
    """The lines in passages of at most MOST characters, each ending at a line."""
    out, now = [], ""
    for line in lines:
        if now and len(now) + len(line) + 1 > MOST:
            out.append(now)
            now = ""
        now += ("\n" if now else "") + line[:MOST]
    if now:
        # A short tail joins the passage before it.
        if out and len(now) < LEAST:
            out[-1] += "\n" + now
        else:
            out.append(now)
    return [p for p in out if len(p) >= LEAST]


def pages(file):
    if file.suffix == ".xml":
        for section in ET.parse(file).getroot().iter("DIV8"):
            yield section.get("N", "").strip("§ "), tidy("\n".join(section.itertext()))
        return
    text = subprocess.run(["pdftotext", "-layout", file, "-"], capture_output=True, check=True).stdout
    for n, page in enumerate(text.decode("utf-8", "replace").split("\f"), 1):
        yield f"PDF page {n}", tidy(page)


def document(source, file):
    found = list(pages(file))
    # Running heads and feet stand on most pages and say nothing of one.
    seen = collections.Counter(line for _, lines in found for line in {*lines[:3], *lines[-3:]})
    often = {line for line, n in seen.items() if n > max(5, len(found) / 5)}
    for where, lines in found:
        if contents(lines):
            continue
        for text in pieces([line for line in lines if line not in often]):
            if RIGHTS.search(" ".join(text.split())):
                continue
            yield {"domain": source["domain"], "title": source["title"], "edition": source["edition"],
                   "where": where, "url": source["url"], "text": text}


def practice(text):
    for block in re.split(r"(?m)^@", text)[1:]:
        head, _, body = block.partition("\n")
        domain, _, title = (part.strip() for part in head.partition("|"))
        yield {"domain": domain, "title": f"Practice note: {title}", "edition": "this harness, 2027-01-02",
               "where": "note", "url": "", "text": " ".join(body.split())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("documents", type=pathlib.Path)
    ap.add_argument("--record", action="store_true", help="write down the hash of a document that has none")
    a = ap.parse_args()
    listed = HERE / "sources.json"
    sources = json.loads(listed.read_text(encoding="utf-8"))
    out = list(practice((HERE / "practice.txt").read_text(encoding="utf-8")))
    for s in sources:
        file = a.documents / s["file"]
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if a.record and not s.get("sha256"):
            s["sha256"] = digest
        if s.get("sha256") != digest:
            sys.exit(f"{file} is not the document sources.json names (sha256 {digest})")
        out += document(s, file)
    if a.record:
        listed.write_text(json.dumps(sources, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    text = "".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in out).encode()
    (HERE / "passages.jsonl.z").write_bytes(zlib.compress(text, 9))
    print(f"{len(out)} passages, {len(text)} bytes, by domain: {dict(collections.Counter(p['domain'] for p in out))}")


if __name__ == "__main__":
    main()
