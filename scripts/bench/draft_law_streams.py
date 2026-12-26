#!/usr/bin/env python3
"""The streams of trial LAW-1 (ONE_MIND.md §3.7.16): what the model wrote, session by session.

Usage: draft_law_streams.py ARCHIVE SPLIT OUT_DIR
  ARCHIVE  a recorded corpus (evidence/mem/corpus-c*/sessions.*)
  SPLIT    three whole numbers a:b:c; the sessions, in name order, go to HOME, FIT and TEST in
           those shares (floor for HOME and FIT, the rest TEST)
Writes OUT_DIR/{home,fit,test}.list, one session a line, its replies' files in order, by tabs, and
prints the counts and one digest per list. A reply is its reasoning, its content and its tool calls,
in that order, as recorded; a reply that does not parse (a refused or cut call) is left out and
counted. Outage folders are not sessions and are left out.

Provenance: written in this repository, 2026-12-26.
"""

import hashlib
import json
import os
import re
import sys
import tarfile

NAME = re.compile(r"(?:^|/)(s\d+)/record/exchanges/(\d+)\.response\.body$")


def reply(body):
    message = json.loads(body)["choices"][0]["message"]
    parts = [message.get("reasoning_content") or "", message.get("content") or ""]
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        parts.append('<tool_call>\n{"name": %s, "arguments": %s}\n</tool_call>' % (
            json.dumps(fn["name"]), fn["arguments"]))
    return "\n".join(p for p in parts if p) + "\n"


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    archive, split, out = sys.argv[1:]
    shares = [int(x) for x in split.split(":")]
    assert len(shares) == 3 and sum(shares) > 0, "SPLIT is a:b:c"
    sessions, unreadable = {}, 0
    with tarfile.open(archive) as tar:
        for member in tar:
            m = NAME.search(member.name)
            if not m or not member.isfile():
                continue
            try:
                text = reply(tar.extractfile(member).read())
            except (ValueError, KeyError, IndexError, TypeError):
                unreadable += 1
                continue
            if text.strip():
                sessions.setdefault(m[1], {})[int(m[2])] = text
    names = sorted(sessions)
    home = len(names) * shares[0] // sum(shares)
    fit = len(names) * shares[1] // sum(shares)
    print("%s: sessions %d, replies %d, unreadable %d" % (
        archive, len(names), sum(len(s) for s in sessions.values()), unreadable))
    for part, chosen in (("home", names[:home]), ("fit", names[home:home + fit]), ("test", names[home + fit:])):
        digest, size = hashlib.sha256(), 0
        with open(os.path.join(out, part + ".list"), "w", encoding="utf-8") as listing:
            for name in chosen:
                os.makedirs(os.path.join(out, name), exist_ok=True)
                paths = []
                for number, text in sorted(sessions[name].items()):
                    path = os.path.join(out, name, "%06d.txt" % number)
                    data = text.encode("utf-8", "surrogatepass")
                    with open(path, "wb") as f:
                        f.write(data)
                    digest.update(b"%d\n" % len(data) + data)
                    size += len(data)
                    paths.append(path)
                listing.write("\t".join(paths) + "\n")
        print("  %-4s sessions %d (%s to %s) bytes %d sha256 %s" % (
            part, len(chosen), chosen[0] if chosen else "-", chosen[-1] if chosen else "-", size, digest.hexdigest()))


if __name__ == "__main__":
    main()
