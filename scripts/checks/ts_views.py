#!/usr/bin/env python3
"""The TypeScript 7.1 beta compiler against the app edge's Rust view types.

    ts_views.py

`bindings/ares/view.ts` is generated from the view types of crates/om-ares
(src/view.rs). Two corpora sit beside them in crates/om-ares/tests/fixtures/:

    views.jsonl          every variant of every type, as the Rust writer
                         writes it (generated; the crate's tests hold it
                         byte-equal and read each line back equal)
    views_refused.jsonl  bodies the Rust reader refuses, each with the member
                         it is refused at (the crate's tests check that) and
                         a verdict for the compiler:
                           shape  the compiler refuses it too
                           rule   the compiler cannot say why it should
                                  (a digest's case, a range, a leading zero)

Each line becomes `const v: <type> = <value>;` under --strict. A written
value the compiler refuses, or a `shape` line it takes, fails the check by
name: the TypeScript a front end compiles against and the bytes the edge
writes and reads are then one type.

The compiler is the one `ts_types.py` pins (same tarball, same SHA-512).

Provenance: written in this repository (packet EDGE-6, 2026-12-24).
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_types import VERSION, compiler  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/om-ares/tests/fixtures"
BINDINGS = ROOT / "bindings/ares/view.ts"


def main():
    if len(sys.argv) != 1:
        sys.exit(__doc__)
    cases = []
    for line in (FIXTURES / "views.jsonl").read_text().splitlines():
        c = json.loads(line)
        cases.append((f"views.jsonl {c['type']} #{len(cases)}", c["type"], c["value"], True))
    for line in (FIXTURES / "views_refused.jsonl").read_text().splitlines():
        c = json.loads(line)
        cases.append((f"refused {c['type']}: {c['why']}", c["type"], c["value"], c["verdict"] == "rule"))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tsc = compiler(d / "npm")
        version = subprocess.run(
            [tsc, "--version"], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        if version != VERSION:
            sys.exit(f"ts_views: the compiler is {version}; this check pins {VERSION}")
        (d / "view.ts").write_bytes(BINDINGS.read_bytes())
        for i, (_, ty, value, _) in enumerate(cases):
            (d / f"c{i}.ts").write_text(
                f'import type {{ {ty} }} from "./view";\n'
                f"export const v: {ty} = {json.dumps(value)};\n"
            )
        flags = ["--noEmit", "--strict", "--pretty", "false", "--lib", "es5", "--types", ""]
        faults = {}
        while True:
            files = [f"c{i}.ts" for i in range(len(cases)) if f"c{i}" not in faults]
            run = subprocess.run(
                [tsc, *flags, "view.ts", *files], cwd=d, capture_output=True, text=True
            )
            if run.returncode == 0:
                break
            before = len(faults)
            for line in run.stdout.splitlines():
                if m := re.match(r"(\w+)\.ts\(\d+,\d+\): error (.*)", line):
                    faults.setdefault(m[1], m[2])
            if len(faults) == before or "view" in faults:
                sys.exit(f"ts_views: the compiler said {run.stdout}{run.stderr}")
    wrong = 0
    for i, (name, _, _, typed) in enumerate(cases):
        took = f"c{i}" not in faults
        if took != typed:
            wrong += 1
            print(f"{name}: the compiler {'took' if took else 'refused'} it")
            if not took:
                print(f"  {faults[f'c{i}']}")
    print(f"ts_views: {len(cases)} values, {wrong} the compiler judged otherwise")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
