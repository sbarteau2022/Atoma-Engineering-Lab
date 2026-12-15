#!/usr/bin/env python3
"""Re-run the PLE engineering checker and say whether Rust has been compared.

Packet PH-2. Provenance: ONE_MIND.md §8.4.8. Standard library only.

The case files under evidence/harness/ph2/cases are the manifests from
tests/test_engineering_verify.py (sample() and the mutations that are JSON).
This script runs engineering_verify.py on each one and checks the text against
evidence/harness/ph2/agree.txt.

The Rust side is NOT RUN until a file evidence/harness/ph2/rust/<case>.txt
exists for every JSON case. That file is the UTF-8 report, or the error text
on its own line, from om_harness_mcp::verify_manifest_json. This script does
not build Rust and does not claim the two sides agree while those files are
absent: it exits 2.

Usage:
    python3 scripts/verify/ph2_agree.py
    PLE_HARNESS=/path/to/src-ple-harness python3 scripts/verify/ph2_agree.py
"""

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = os.path.join(ROOT, "evidence", "harness", "ph2", "cases")
AGREE = os.path.join(ROOT, "evidence", "harness", "ph2", "agree.txt")
RUST = os.path.join(ROOT, "evidence", "harness", "ph2", "rust")
PLE = os.environ.get(
    "PLE_HARNESS", "/Users/alexbutkovich/dev/src-ple-harness"
)

JSON_CASES = (
    "clean",
    "geometry",
    "geometry_nonpositive",
    "graph",
    "imbalance",
    "imbalance_zero",
    "units_parsec",
    "duplicate_id",
    "empty",
    "too_many",
)


def load_agree():
    text = open(AGREE, encoding="utf-8").read()
    blocks = {}
    name = None
    kind = None
    body = []
    for line in text.splitlines():
        if line.startswith("== "):
            if name is not None:
                blocks[name] = (kind, "\n".join(body).strip())
            name = line[3:].strip()
            kind = None
            body = []
            continue
        if name is None:
            continue
        if line in ("python-ok", "python-err", "python-dump-err"):
            kind = line
            body = []
            continue
        if line.startswith("rust ") or line.startswith("note:"):
            if body and body[-1] == "":
                body.pop()
            continue
        body.append(line)
    if name is not None:
        blocks[name] = (kind, "\n".join(body).strip())
    return blocks


def python_one(verify, name):
    path = os.path.join(CASES, name + ".json")
    manifest = json.loads(open(path, encoding="utf-8").read())
    encoded = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    try:
        result = verify(manifest)
    except ValueError as exc:
        return "python-err", str(exc), encoded
    rendered = json.dumps(result, sort_keys=True, separators=(",", ":"))
    if result["input_sha256"] != hashlib.sha256(encoded).hexdigest():
        raise SystemExit(f"{name}: input_sha256 is not the canonical bytes")
    return "python-ok", rendered, encoded


def main():
    sys.path.insert(0, PLE)
    try:
        from engineering_verify import verify
    except Exception as exc:
        print(f"cannot import engineering_verify from {PLE}: {exc}")
        return 1
    recorded = load_agree()
    python_bad = False
    for name in JSON_CASES:
        kind, got, _encoded = python_one(verify, name)
        want = recorded.get(name)
        if want != (kind, got):
            python_bad = True
            print(f"PYTHON DIFFER {name}")
            print(f"  recorded {want}")
            print(f"  now      {(kind, got)}")
        else:
            print(f"python {name} {kind}")
    missing = [name for name in JSON_CASES if not os.path.isfile(os.path.join(RUST, name + ".txt"))]
    if python_bad:
        return 1
    if missing:
        print("Rust side: NOT RUN")
        print("missing " + ", ".join(missing))
        return 2
    rust_bad = False
    for name in JSON_CASES:
        kind, got, _encoded = python_one(verify, name)
        rust = open(os.path.join(RUST, name + ".txt"), encoding="utf-8").read().strip()
        same = rust == got
        if not same:
            rust_bad = True
            print(f"RUST DIFFER {name}")
        else:
            print(f"agree {name}")
    return 1 if rust_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
