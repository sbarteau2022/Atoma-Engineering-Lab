#!/usr/bin/env python3
# The bench reader (ONE_MIND.md §8.4.7 wave 6, packet B-1).
#
# Provenance: written in this repository, 2026-12-15. Consumer: the owner,
# or the certifier auditing a sitting. The reader does not decide anything
# on its own; it verifies the raw manifest and asks the per-PR-ID reader
# under scripts/bench/readers/ for the verdict. A PR-ID with no reader is
# refused by name.
#
# Usage: read.py <PR-ID>
#          [--run <path>]      directory of raw files; default: the newest
#                              one under evidence/bench/<PR-ID>/
#          [--reader <path>]   override the registry lookup

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path


def die(code: int, msg: str) -> None:
    print(f"read.py: {msg}", file=sys.stderr)
    raise SystemExit(code)


def workspace_root() -> Path:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError:
        die(2, "not inside a git working tree")
    return Path(out)


def newest_run(root: Path, pr_id: str) -> Path:
    base = root / "evidence" / "bench" / pr_id
    if not base.is_dir():
        die(20, f"no raw files for {pr_id}: {base} does not exist")
    runs = sorted(p for p in base.iterdir() if p.is_dir())
    if not runs:
        die(20, f"no raw files for {pr_id}: {base} holds no run directories")
    return runs[-1]


def verify_manifest(run_dir: Path) -> None:
    manifest = run_dir / "MANIFEST.sha256"
    if not manifest.is_file():
        die(21, f"MANIFEST.sha256 is missing from {run_dir}")
    for idx, raw in enumerate(manifest.read_text().splitlines(), start=1):
        line = raw.strip()
        if line.startswith("# void:"):
            # Certifier fix 2026-12-15: run.sh marks a sitting void when the
            # thermal gate refuses it after the run; no verdict is read from it.
            die(23, f"{manifest}:{idx}: the sitting is void ({line[7:].strip()})")
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            die(21, f"{manifest}:{idx}: not `<sha256>  <path>`")
        expected, name = parts[0].lower(), parts[1]
        file_path = run_dir / name
        if not file_path.is_file():
            die(21, f"{manifest}:{idx}: {name} does not exist in {run_dir}")
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if digest != expected:
            die(
                21,
                f"{manifest}:{idx}: {name} SHA-256 is {digest}, manifest says {expected}",
            )


def resolve_reader(root: Path, pr_id: str, override: str | None) -> Path:
    if override:
        reader = Path(override)
        if not reader.is_absolute():
            reader = (root / reader).resolve()
    else:
        slug = pr_id.lower()
        reader = root / "scripts" / "bench" / "readers" / f"{slug}.py"
    if not reader.is_file():
        die(
            22,
            f"no reader registered for {pr_id} "
            f"(no scripts/bench/readers/{pr_id.lower()}.py and no --reader)",
        )
    return reader


def main() -> int:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("pr_id")
    parser.add_argument("--run", default=None)
    parser.add_argument("--reader", default=None)
    args = parser.parse_args()

    root = workspace_root()
    run_dir = Path(args.run) if args.run else newest_run(root, args.pr_id)
    if not run_dir.is_absolute():
        run_dir = (root / run_dir).resolve()
    if not run_dir.is_dir():
        die(20, f"--run is not a directory: {run_dir}")

    verify_manifest(run_dir)
    reader = resolve_reader(root, args.pr_id, args.reader)

    # Delegate: the per-PR-ID reader gets the raw directory as its only
    # argument. Its stdout is this process's stdout and its exit code is
    # this process's exit code. Nothing is interpreted here.
    result = subprocess.run(
        [sys.executable, str(reader), str(run_dir)],
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
