#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-15, packet B-1 test fixture.
# A canned reader that opens the raw run directory, reads raw.log, and prints
# a line the test can grep on. Used by scripts/bench/tests/test_read.sh.
import sys
from pathlib import Path

if len(sys.argv) != 2:
    print("canned_reader.py: want exactly one argument: <run dir>", file=sys.stderr)
    sys.exit(2)
run_dir = Path(sys.argv[1])
raw = (run_dir / "raw.log").read_text()
print(f"canned reader read raw.log of {len(raw)} bytes")
