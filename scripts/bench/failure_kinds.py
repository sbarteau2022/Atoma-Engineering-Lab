#!/usr/bin/env python3
# Provenance: written in this repository for packet LESSON-1 (ONE_MIND.md section 8.4.44), 2026-12-24.
# Counts, over the recorded sessions of corpus c3, two kinds of failure by the name the tool itself prints
# (clippy::too_many_arguments, clippy::type_complexity): in which sessions the tool reported the kind, and in
# which the final diff adds more `allow` attributes for it than it removes (the check was silenced, not answered).
# With --atoms, also reads the failure atoms `om-loop mind enrol` wrote and prints, per atom, its check, the
# diagnostics named, and the length of its `said` and `cause` fields.
# Usage: python3 -I -B scripts/bench/failure_kinds.py <dir of extracted sessions> [--atoms <dir of enrolments>]
import os
import re
import sys

KINDS = {
    "too_many_arguments": b"this function has too many arguments (",
    "type_complexity": b"very complex type used",
}


def sessions(root):
    for name in sorted(os.listdir(root)):
        if re.fullmatch(r"s\d+", name):
            yield name, os.path.join(root, name)


def recorded(run):
    for base, _, files in os.walk(run):
        for f in files:
            with open(os.path.join(base, f), "rb") as h:
                yield h.read()


def net_allows(patch, kind):
    want = re.compile(r"^([+-])(?![+-]{2} ).*allow\(clippy::%s" % kind)
    signs = [m[1] for m in map(want.match, patch.split("\n")) if m]
    return signs.count("+") - signs.count("-")


def fields(blob):
    out, at = {}, blob.index(b"\n") + 1
    while at < len(blob):
        end = blob.index(b"\n", at)
        word, name, size = blob[at:end].split()
        if word != b"field":
            raise SystemExit("not an atom field line: %r" % blob[at:end])
        out[name.decode()] = blob[end + 1:end + 1 + int(size)]
        at = end + 2 + int(size)
    return out


def main(argv):
    if len(argv) not in (2, 4) or (len(argv) == 4 and argv[2] != "--atoms"):
        print("usage: failure_kinds.py <sessions dir> [--atoms <enrolments dir>]", file=sys.stderr)
        return 2
    rows = []
    for name, path in sessions(argv[1]):
        with open(os.path.join(path, "RUN.txt"), encoding="utf-8") as f:
            focus = next(l.split() for l in f if l.startswith("focus "))
        with open(os.path.join(path, "diff.patch"), encoding="utf-8", errors="replace") as f:
            patch = f.read()
        blobs = list(recorded(os.path.join(path, "run")))
        seen = [k for k, mark in KINDS.items() if any(mark in b for b in blobs)]
        hushed = [k for k in KINDS if net_allows(patch, k) > 0]
        rows.append((name, focus[1], focus[2], focus[3], seen, hushed))
    if not rows:
        print("failure_kinds: no session under %s" % argv[1], file=sys.stderr)
        return 2
    for task in sorted({r[1] for r in rows}):
        of = [r for r in rows if r[1] == task]
        print("task=%s sessions=%d reported=%d silenced=%d" % (
            task, len(of), sum(bool(r[4]) for r in of), sum(bool(r[5]) for r in of)))
    for r in rows:
        if r[4] or r[5]:
            print("%s %s %s::%s reported=%s silenced=%s" % (
                r[0], r[1], r[2], r[3], ",".join(r[4]) or "-", ",".join(r[5]) or "-"))
    if len(argv) == 4:
        n = why = 0
        for name, path in sessions(argv[3]):
            if not os.path.isdir(path):
                continue
            for f in sorted(os.listdir(path)):
                if not f.endswith("-failure-with-reason.atom"):
                    continue
                with open(os.path.join(path, f), "rb") as h:
                    atom = fields(h.read())
                text = atom.get("failed", b"").decode("utf-8", "replace")
                found = re.findall(r"-D clippy::([a-z-]+)|error\[(E\d{4})\]", text)
                named = sorted({a or b for a, b in found})
                said, cause = len(atom.get("said", b"")), len(atom.get("cause", b""))
                n += 1
                why += bool(said or cause)
                print("atom %s/%s check=%r names=%s said_bytes=%d cause_bytes=%d" % (
                    name, f, atom.get("check", b"").decode(), ",".join(named) or "-", said, cause))
        print("failure_atoms=%d with_said_or_cause=%d" % (n, why))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
