#!/usr/bin/env python3
"""The digest of the native engine's sources at a commit, as `om_intel::NativeSources` states it for a build.

Usage: native_sources.py COMMIT...          print the digest of each commit
       native_sources.py --tree             print the digest of the files as they are on disk
       native_sources.py --rows             hold every pin in `ARCH_RECEIPTS` (crates/om-intel/src/registry.rs)
                                            to the commit its line names; exit 1 if one differs

Why: a parity row proves the engine it was read on. A row's run files name its commit, and this turns the commit
into the digest the server compares with its own build. It needs the commits in the clone.

The files are what crates/om-engine-sys/build.rs compiles on macOS with the `mlx` feature, and every header they
include by quotes; the torus kernel and the files for other platforms are left out. Only `native/rt` counts: the
compiler, its switches and MLX's own files are not in it (MLX's version is checked apart, `check_build`).
Provenance: written in this repository (2026-12-26).
"""
import hashlib
import re
import subprocess
import sys

NOT_ON_A_MAC = {"rt_torus_kernel.mm", "rt_accel_mlx.cpp", "rt_paged_sdpa_portable.cpp"}
REGISTRY = "crates/om-intel/src/registry.rs"


def show(commit, path):
    if commit is None:
        with open(path, "rb") as f:
            return f.read()
    r = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True)
    if r.returncode:
        sys.exit(f"native_sources: no {path} at {commit}: {r.stderr.decode().strip()}")
    return r.stdout


def files(commit):
    build = show(commit, "crates/om-engine-sys/build.rs").decode()
    pending = [f"native/rt/{n}" for n in set(re.findall(r'"(rt_\w+\.(?:cpp|mm))"', build)) - NOT_ON_A_MAC]
    seen = {}
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen[path] = show(commit, path)
        for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"', seen[path].decode(), re.M):
            if not name.startswith(("mlx/", "metal_cpp/")):
                pending.append(f"native/rt/{name}")
    return seen


def digest(parts):
    """`EngineDigest::of` over (name, SHA-256 of the file), in name order."""
    h = hashlib.sha256(b"om-intel-engine-build-v1")
    for name in sorted(parts):
        for text in (name.encode(), hashlib.sha256(parts[name]).digest()):
            h.update(len(text).to_bytes(8, "little") + text)
    return h.hexdigest()


def main(args):
    if args == ["--tree"]:
        print(digest(files(None)))
        return 0
    if args == ["--rows"]:
        text = open(REGISTRY, encoding="utf-8").read()
        pins = re.findall(r'row: "(R-\d+)",\s*// Read at commit (\w+)\.\s*sources: Some\(\s*"(\w{64})"', text)
        if not pins:
            sys.exit(f"native_sources: no pin found in {REGISTRY}")
        bad = 0
        for row, commit, pin in pins:
            found = digest(files(commit))
            bad += found != pin
            print(f"{row} {commit} {found} {'ok' if found == pin else 'PINNED ' + pin}")
        return 1 if bad else 0
    if not args or any(a.startswith("-") for a in args):
        sys.exit(__doc__)
    for commit in args:
        parts = files(commit)
        print(f"{commit} {digest(parts)} files={len(parts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
