"""python -m om_read FILE [--render-dir DIR] [--lines] : prints the reading as JSON.
Exit status 2 when nothing at all could be read.

Provenance: written in this repository (PLE readers, READ-1, 2026-12-25).
"""

from __future__ import annotations

import argparse
import sys

from . import read
from .facts import dumps


def main() -> int:
    ap = argparse.ArgumentParser(prog="om_read")
    ap.add_argument("file")
    ap.add_argument("--render-dir", default=None, help="where scanned pages and attachments are written")
    ap.add_argument("--no-lines", action="store_true", help="leave out the line-by-line text")
    a = ap.parse_args()
    r = read(a.file, a.render_dir)
    if a.no_lines:
        r.lines = []
    sys.stdout.write(dumps(r) + "\n")
    return 2 if not r.facts and not r.lines else 0


if __name__ == "__main__":
    sys.exit(main())
