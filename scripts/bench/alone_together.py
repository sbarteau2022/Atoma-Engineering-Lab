#!/usr/bin/env python3
"""Whether a request's tokens depend on what runs beside it (packet GDN-ONE, evidence/metal4/gdn-one/PREREG.txt).

The folder holds what the test `step_stream` of crates/om-drive printed: `alone-<i>`, request i by itself, and
`together`, the first 2, 3 and so on of the same requests at once. Every reply must equal its own alone. Exit 1 if one
does not, or if a reply is missing. Provenance: written in this repository, 2026-12-29.
Usage: alone_together.py <folder>
"""
import json
import pathlib
import sys

folder = pathlib.Path(sys.argv[1])
alone = {}
for path in folder.glob("alone-*"):
    (line,) = path.read_text().splitlines()
    alone[int(path.name.split("-")[1]) - 1] = json.loads(line)["text"]
runs = {}
for line in (folder / "together").read_text().splitlines():
    said = json.loads(line)
    runs.setdefault(int(said["label"]), {})[said["stream"]] = said["text"]
bad = not alone or sorted(runs) != list(range(2, len(alone) + 1))
print(f"{len(alone)} requests alone, {len(set(alone.values()))} different replies")
bad |= len(set(alone.values())) < 2  # equal replies would show nothing
for n, replies in sorted(runs.items()):
    same = sum(replies.get(i) == alone.get(i) for i in range(n))
    print(f"{n} together: {same} of {n} replies are the reply alone")
    bad |= same != n or len(replies) != n
print("DIFFERENT" if bad else "SAME")
sys.exit(bad)
