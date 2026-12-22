#!/usr/bin/env python3
"""Read or edit one block of README.md without reading the rest of it.

A block is the text between `<!-- block:NAME -->` and `<!-- /block:NAME -->`,
each marker alone on its line. Blocks do not nest and each name appears once.

  readme_block.py list                    name, first and last line, bytes
  readme_block.py get NAME                print the block's body
  readme_block.py set NAME [FILE|-]       replace the body (from FILE or stdin)
  readme_block.py replace NAME OLD NEW    replace OLD, which must occur exactly
                                          once in the block, by NEW

`--file PATH` targets another markdown file. A write replaces the file
atomically, then runs scripts/docs/check_readme.py when the target is the
repository README; a failing check restores the old text and exits 1.
Every refusal names the block and the reason. Provenance: written for the
README-condense task (2026-12-22); consumers are agents and the docs janitor.
"""
import argparse, os, pathlib, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OPEN = re.compile(r"^<!-- block:([a-z0-9][a-z0-9-]*) -->$")
CLOSE = re.compile(r"^<!-- /block:([a-z0-9][a-z0-9-]*) -->$")


class BlockError(Exception):
    pass


def parse(lines):
    """Map name -> (open index, close index) over a list of lines (no newlines)."""
    blocks, current = {}, None
    for i, line in enumerate(lines):
        o, c = OPEN.match(line), CLOSE.match(line)
        if o:
            if current:
                raise BlockError(f"line {i + 1}: block {o[1]} opens inside block {current[0]}")
            if o[1] in blocks:
                raise BlockError(f"line {i + 1}: block {o[1]} appears twice")
            current = (o[1], i)
        elif c:
            if not current or current[0] != c[1]:
                raise BlockError(f"line {i + 1}: block {c[1]} closes but is not open")
            blocks[c[1]] = (current[1], i)
            current = None
        elif "<!-- block:" in line or "<!-- /block:" in line:
            raise BlockError(f"line {i + 1}: block marker not alone on its line or bad name")
    if current:
        raise BlockError(f"block {current[0]} opens at line {current[1] + 1} and never closes")
    return blocks


def find(blocks, name):
    if name not in blocks:
        raise BlockError(f"no block {name}; blocks: {', '.join(blocks) or 'none'}")
    return blocks[name]


def write(path, text, check):
    old = path.read_text()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".readme_block.")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    if check:
        r = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "scripts/docs/check_readme.py")])
        if r.returncode:
            path.write_text(old)
            raise BlockError("check_readme.py failed on the edited README; the old text is restored")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", default=str(ROOT / "README.md"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    g = sub.add_parser("get"); g.add_argument("name")
    s = sub.add_parser("set"); s.add_argument("name"); s.add_argument("source", nargs="?", default="-")
    r = sub.add_parser("replace"); r.add_argument("name"); r.add_argument("old"); r.add_argument("new")
    a = ap.parse_args(argv)
    path = pathlib.Path(a.file).resolve()
    text = path.read_text()
    trailing = text.endswith("\n")
    lines = text.split("\n")[:-1] if trailing else text.split("\n")
    try:
        blocks = parse(lines)
        if a.cmd == "list":
            for name, (o, c) in blocks.items():
                body = "\n".join(lines[o + 1:c])
                print(f"{name}\tlines {o + 2}-{c}\t{len(body.encode())} bytes")
            return 0
        o, c = find(blocks, a.name)
        body = "\n".join(lines[o + 1:c])
        if a.cmd == "get":
            print(body)
            return 0
        if a.cmd == "set":
            new = sys.stdin.read() if a.source == "-" else pathlib.Path(a.source).read_text()
            new = new.rstrip("\n")
        else:
            n = body.count(a.old)
            if n != 1:
                raise BlockError(f"block {a.name}: the old text occurs {n} times, need exactly 1")
            new = body.replace(a.old, a.new)
        new_lines = new.split("\n") if new else []
        parse(new_lines)  # a body may not carry block markers of its own
        if any(OPEN.match(l) or CLOSE.match(l) for l in new_lines):
            raise BlockError(f"block {a.name}: the new body holds a block marker")
        out = lines[:o + 1] + new_lines + lines[c:]
        write(path, "\n".join(out) + ("\n" if trailing else ""), path == (ROOT / "README.md").resolve())
        print(f"block {a.name}: {len(body.encode())} -> {len(new.encode())} bytes")
        return 0
    except BlockError as e:
        print(f"readme_block: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
