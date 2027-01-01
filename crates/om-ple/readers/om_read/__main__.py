"""python -m om_read FILE [--render-dir DIR] [--lines] : prints the reading as JSON.
Exit status 2 when nothing at all could be read.

python -m om_read BRIEF --against FILE... : prints what the brief states beside
what the files state (claims.py).

python -m om_read FILE --values : prints every value of a data file under a
name (values.py).

Provenance: written in this repository (PLE readers, READ-1, 2026-12-25).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import read
from .facts import READER_VERSION, dumps


def main() -> int:
    ap = argparse.ArgumentParser(prog="om_read")
    ap.add_argument("file")
    ap.add_argument("--render-dir", default=None, help="where scanned pages and attachments are written")
    ap.add_argument("--no-lines", action="store_true", help="leave out the line-by-line text")
    ap.add_argument("--against", nargs="*", metavar="FILE", help="survey the file, a brief, against these")
    ap.add_argument("--values", action="store_true", help="every value of a data file, under a name")
    ap.add_argument("--trace", action="store_true", help="include located prose quantities")
    ap.add_argument("--excerpt", help="read text for delivery claims (optional ZIP member)")
    ap.add_argument("--scenario", action="store_true", help="work a declared engineering case")
    a = ap.parse_args()
    if a.scenario:
        from .scenario import check
        print(json.dumps({"text": check(Path(a.file))}, allow_nan=False))
        return 0
    if a.excerpt is not None:
        from .values import excerpt
        try:
            text = excerpt(Path(a.file), a.excerpt)
            if len(text.encode()) > 4 << 20:
                raise ValueError("evidence text over 4 MiB")
            found = {"text": text}
        except Exception as exc:
            found = {"broken": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(found, ensure_ascii=False))
        return 0
    if a.values or a.trace:
        from .values import of
        try:
            found = {"values": of(Path(a.file), trace=a.trace)}
        except ImportError:
            raise
        except Exception as exc:  # said in the answer: the caller sees why
            found = {"broken": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(found, ensure_ascii=False) + "\n")
        return 0
    if a.against is not None:
        from .claims import survey
        limits = []
        claims = survey(Path(a.file), [Path(f) for f in a.against], limits)
        found = {"reader_version": READER_VERSION, "claims": claims, "limits": limits}
        sys.stdout.write(json.dumps(found, ensure_ascii=False) + "\n")
        return 0
    r = read(a.file, a.render_dir)
    if a.no_lines:
        r.lines = []
    sys.stdout.write(dumps(r) + "\n")
    return 2 if not r.facts and not r.lines else 0


if __name__ == "__main__":
    sys.exit(main())
