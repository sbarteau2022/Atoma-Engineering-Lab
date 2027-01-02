#!/usr/bin/env python3
"""Fail when a crate certified bit exact (crate_math.toml) holds a float that its entry does not name.

Integer math gives the same bits everywhere; a float does so only where it is stored or compared, so each such line is named
with its reason. Comments, strings and unit-test modules, inline or in files of their own, are not read. A listed line that is gone fails too.
Text does not show the type of a value that another crate made, so a certified crate also denies clippy::float_arithmetic, which
does (the CI's clippy step enforces it), and takes in no source from elsewhere.
Provenance: written in this repository (2026-12-27, owner's rule: certify the math of each crate). Consumer: the scope job of
the CI gate. Usage: check_crate_math.py [--root DIR] [--list FILE]
"""
import argparse, pathlib, re, sys, tomllib

HERE = pathlib.Path(__file__).resolve()
FLOAT = re.compile(r"\bf(?:16|32|64|128)\b|(?<!\.)\b\d[\d_]*\.(?![.\w])|(?<!\.)\b\d[\d_]*\.\d|(?<!\.)\b\d[\d_]*(?:\.\d+)?[eE][+-]?\d|\b\d[\d_]*_?f(?:16|32|64|128)\b")
LINT = "#![cfg_attr(not(test), deny(clippy::float_arithmetic))]"
HOLE = re.compile(r"\binclude!|#\[path\b|\b(?:allow|warn|expect)\([^)]*\bfloat_arithmetic\b")
# In order: raw string, string, char, line comment, block comment.
SKIP = re.compile(r'r(#*)".*?"\1|"(?:\\.|[^"\\])*"|\'(?:\\.[^\']*|[^\\\'])\'|//[^\n]*|/\*.*?\*/', re.S)
TESTS = re.compile(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))? )?mod \w+ \{")
TEST_FILE = re.compile(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))? )?mod (\w+);")
# A test module whose file is named by a path: no code of the crate. Its file, if it is in src, is read like any other.
TEST_PATH = re.compile(r"#\[cfg\(test\)\]\s*#\[path\b[^\]]*\]\s*(?:pub(?:\([^)]*\))? )?mod \w+;")
SHIPPED = re.compile(r"\bmod (\w+);")


def code(text):
    """`text` without strings, comments and `#[cfg(test)] mod` blocks, line for line."""
    text = SKIP.sub(lambda m: '""' + "\n" * m[0].count("\n") if m[0][0] in "\"r" else "\n" * m[0].count("\n"), text)
    text = TEST_PATH.sub(lambda m: "\n" * m[0].count("\n"), text)
    while m := TESTS.search(text):
        depth, end = 1, m.end()
        while depth and end < len(text):
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        text = text[: m.start()] + "\n" * text[m.start():end].count("\n") + text[end:]
    return text


def test_files(path, text):
    """Where the modules that `path` declares under `#[cfg(test)]` live, and no other line of it declares: file and folder of each."""
    home = path.parent if path.name in ("lib.rs", "main.rs", "mod.rs") else path.with_suffix("")
    return {home / (name + end) for name in set(TEST_FILE.findall(text)) - set(SHIPPED.findall(TEST_FILE.sub("", text))) for end in (".rs", "")}


def check(src, allowed):
    bad, seen = [], set()
    if LINT not in (src / "lib.rs").read_text().splitlines():
        bad.append(f"src/lib.rs: a certified crate states {LINT}")
    texts = {path: code(path.read_text()) for path in sorted(src.rglob("*.rs"))}
    tests = set().union(*(test_files(path, text) for path, text in texts.items()))
    for path, text in texts.items():
        if tests & {path, *path.parents}:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if HOLE.search(line):
                bad.append(f"{path.relative_to(src.parent)}:{n}: this takes code out of the check's sight: {line}")
            if FLOAT.search(line):
                seen.add(line)
                if line not in allowed:
                    bad.append(f"{path.relative_to(src.parent)}:{n}: a float not named in crate_math.toml: {line}")
    return bad + [f"named in crate_math.toml and not in src: {line}" for line in sorted(allowed - seen)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=HERE.parents[2])
    ap.add_argument("--list", type=pathlib.Path, default=HERE.with_name("crate_math.toml"))
    args = ap.parse_args()
    listed = tomllib.loads(args.list.read_text())
    crates = {p.parent.name for p in (args.root / "crates").glob("*/Cargo.toml")}
    bad = [f"{name}: listed but is not a crate" for name in sorted(listed.keys() - crates)]
    for name in sorted(listed.keys() & crates):
        bad += [f"{name}: {b}" for b in check(args.root / "crates" / name / "src", set(listed[name]))]
    print("\n".join("MATH: " + b for b in bad) or f"crate math OK: {len(listed)} of {len(crates)} crates certified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
