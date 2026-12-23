#!/usr/bin/env python3
"""Fail when a base crate gains a direct dependent or outgrows its recorded size and crate_limits.toml does not say so.

A base crate has BASE or more direct workspace dependents (scope.py's map: dependencies of any kind, itself left out):
a change to it tests all of them. ONE_MIND.md §3.3 has the rules; raising a limit is a line of the pull request that
needs it, so it is reviewed there.
Provenance: written in this repository (2026-12-23). Consumer: the scope job of the CI gate.
Usage: check_crate_limits.py [--root DIR] [--limits FILE]
"""
import argparse, pathlib, sys, tomllib

HERE = pathlib.Path(__file__).resolve()
BASE = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=HERE.parents[2])
    ap.add_argument("--limits", type=pathlib.Path, default=HERE.with_name("crate_limits.toml"))
    args = ap.parse_args()
    sys.path.insert(0, str(args.root / "scripts/ci"))
    import scope
    crates, limits, bad = scope.workspace(args.root), tomllib.loads(args.limits.read_text()), []
    for name in sorted(limits.keys() - crates.keys()):
        bad.append(f"{name}: has limits but is not a crate")
    for name, (where, _) in crates.items():
        users = {c for c, (_, deps) in crates.items() if name in deps} - {name}
        lines = sum(len(p.read_bytes().splitlines()) for p in (args.root / where / "src").rglob("*.rs"))
        if name not in limits:
            if len(users) >= BASE:
                bad.append(f"{name}: {len(users)} direct dependents and no entry in {args.limits.name}")
            continue
        new = sorted(users - set(limits[name]["dependents"]))
        if new:
            bad.append(f"{name}: new direct dependents {', '.join(new)}")
        if lines > limits[name]["src_lines"]:
            bad.append(f"{name}: src has {lines} lines, limit {limits[name]['src_lines']}")
    print("crate limits OK" if not bad else "\n".join("LIMIT: " + b for b in bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
