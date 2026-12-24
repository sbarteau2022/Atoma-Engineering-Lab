#!/usr/bin/env python3
"""The TypeScript 7.1 beta compiler against the work call's Rust gate.

    ts_types.py OM_LOOP [CORPUS]

`bindings/WorkPlan.ts` is generated from the Rust types (crates/om-harness/
src/ir/work_plan.rs). This script gives every call of the corpus to both
gates: the pinned compiler, as `const call: WorkPlan = <the call>;` under
--strict, and `OM_LOOP call check`, which is the gate the agent loop runs.
A corpus line says which verdict a call must get:

    typed   both take it
    shape   both refuse it
    rule    the Rust gate refuses it; the compiler cannot say why it should

So the compiler refuses nothing the loop runs, and the loop runs nothing the
compiler refuses. A line that gets another verdict from either side fails the
check by name.

The compiler is one npm tarball, fetched from the registry and used only if
its SHA-512 is the one below. TS_COMPILER=PATH uses a `tsc` already there.

Provenance: written in this repository (packet KIT-3, 2026-12-24).
"""

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VERSION = "7.1.0-beta"
URL = (
    "https://registry.npmjs.org/@typescript/typescript-linux-x64/-/"
    f"typescript-linux-x64-{VERSION}.tgz"
)
SHA512 = "kcD51ihf+pnI5KT4uQQYG04OpwznaZYBlIQhDhl8fflFd27NktxXsUeguxZyvUMyWfum7IF2bBS6Jv7ox0AgFQ=="
ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "crates/om-harness/tests/fixtures/work_calls.jsonl"
VERDICTS = {"typed": (True, True), "shape": (False, False), "rule": (True, False)}


def compiler(into):
    """The pinned `tsc`, unpacked under `into`."""
    given = os.environ.get("TS_COMPILER")
    if given:
        return given
    with urllib.request.urlopen(URL, timeout=60) as r:
        tarball = r.read()
    got = base64.b64encode(hashlib.sha512(tarball).digest()).decode()
    if got != SHA512:
        sys.exit(f"ts_types: {URL} has SHA-512 {got}; this check pins {SHA512}")
    with tarfile.open(fileobj=io.BytesIO(tarball)) as t:
        t.extractall(into, filter="data")
    return str(next(Path(into).glob("*/lib/tsc")))


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    om_loop = sys.argv[1]
    corpus = Path(sys.argv[2]) if len(sys.argv) == 3 else CORPUS
    cases = [json.loads(line) for line in corpus.read_text().splitlines()]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tsc = compiler(d / "npm")
        version = subprocess.run(
            [tsc, "--version"], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        if version != VERSION:
            sys.exit(f"ts_types: the compiler is {version}; this check pins {VERSION}")
        (d / "WorkPlan.ts").write_bytes((ROOT / "bindings/WorkPlan.ts").read_bytes())
        for i, c in enumerate(cases):
            (d / f"c{i}.ts").write_text(
                'import type { WorkPlan } from "./WorkPlan";\n'
                f"export const call: WorkPlan = {c['call']}\n;\n"
            )
        flags = ["--noEmit", "--strict", "--pretty", "false", "--lib", "es5", "--types", ""]
        faults = {}
        # A file that does not parse stops the compiler before it looks at the
        # types of any, so the ones it refused are left out and it runs again
        # until it refuses none.
        while True:
            files = [f"c{i}.ts" for i in range(len(cases)) if f"c{i}" not in faults]
            run = subprocess.run(
                [tsc, *flags, "WorkPlan.ts", *files], cwd=d, capture_output=True, text=True
            )
            if run.returncode == 0:
                break
            before = len(faults)
            for line in run.stdout.splitlines():
                if m := re.match(r"(\w+)\.ts\(\d+,\d+\): error (.*)", line):
                    faults.setdefault(m[1], m[2])
            if len(faults) == before or "WorkPlan" in faults:
                sys.exit(f"ts_types: the compiler said {run.stdout}{run.stderr}")
        # A call's text holds no line break; one with no text at all is
        # given as a space, because `call check` skips an empty line.
        (d / "calls").write_text("".join((c["call"] or " ") + "\n" for c in cases))
        out = subprocess.run(
            [om_loop, "call", "check", str(d / "calls")], capture_output=True, text=True
        )
        said = out.stdout.splitlines()
        if len(said) != len(cases):
            sys.exit(f"ts_types: {om_loop} said {len(said)} of {len(cases)}: {out.stderr}")
    wrong = 0
    for i, (c, rust) in enumerate(zip(cases, said)):
        got = (f"c{i}" not in faults, rust.startswith("typed "))
        if got != VERDICTS[c["verdict"]]:
            wrong += 1
            print(f"{c['name']}: marked {c['verdict']}")
            print(f"  TypeScript {VERSION}: {faults.get(f'c{i}', 'typed')}")
            print(f"  om-loop: {rust}")
    count = {v: sum(c["verdict"] == v for c in cases) for v in VERDICTS}
    print(f"ts_types: {len(cases)} calls {count}, {wrong} with another verdict")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
