#!/usr/bin/env python3
"""Checks the app edge's page and builds the folder `om-ares serve --app` reads.

    ares_app.py [OUT]

The sources are `apps/ares/src` and the generated `bindings/ares/view.ts`.
There is no package, no bundler and no third-party file: the pinned compiler
of `ts_types.py` turns each .ts into one module under --strict, and the rest
is copied.

Checked first, over the sources (G-APP-1 and the security card of ONE_MIND.md
§3.4.2.1):

    - no type of the edge is declared again: every body has the generated type
    - only wire.ts asks the network, reads JSON or asserts a type
    - nowhere `any`, a check switched off, markup made of a string, code made
      of a string, storage, cookies, a second window, or an address elsewhere

OUT, which must not exist, is made for this account alone: the files and a
MANIFEST naming each with its SHA-256, and the types they were built from.
With no OUT the checks and the compiler run and nothing is kept.

Provenance: written in this repository (packet EDGE-7, 2026-12-25).
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_types import VERSION, compiler  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "apps/ares/src"
VIEW = ROOT / "bindings/ares/view.ts"
NAME = re.compile(r"[a-z0-9-]+\.(html|css|ts)")
# What wire.ts alone may hold.
WIRE = {
    "the network": r"\bfetch\b|\bXMLHttpRequest\b|\bWebSocket\b|\bnew\s+EventSource\b|\bsendBeacon\b",
    "reading JSON": r"\bJSON\s*\.\s*parse\b|\.json\s*\(",
    "a type assertion": r"\bas\s+(?!const\b)[A-Za-z{(\[]",
}
# What no file may hold.
NEVER = {
    "any": r"\bany\b",
    "a check switched off": r"@ts-|eslint-",
    "markup made of a string": r"\b(inner|outer)HTML\b|\binsertAdjacentHTML\b|\bcreateContextualFragment\b"
                               r"|\bDOMParser\b|\bsetHTMLUnsafe\b|\bsrcdoc\b|document\s*\.\s*write",
    "code made of a string": r"\beval\b|\bFunction\s*\(|\bimport\s*\(",
    "storage": r"\b(local|session)Storage\b|\bindexedDB\b|\bcookie\b|\bcaches\b|\bserviceWorker\b",
    "another window": r"\bwindow\s*\.\s*open\b|\bpostMessage\b|\btarget\s*=",
    "an address elsewhere": r"https?:|wss?:|[\"'(`]//",
    # The page policy stops a request to another address, not a visit there.
    "leaving the page": r"\blocation\b[\"'\]]*\s*(\.\s*(?!hash\b)\w+\s*)?=(?!=)|\blocation\s*\[|\blocation\s*\.\s*(assign|replace)\b"
                        r"|\[\s*[\"'`]location",
    "a handler in markup": r"<[^>]*\son[a-z]+\s*=",
    "a form": r"<form\b|[\"']form[\"']",
}


def code(text, suffix):
    """The text without its comments, line for line."""
    blank = lambda m: re.sub(r"[^\n]", " ", m[0])  # noqa: E731
    if suffix == ".html":
        return re.sub(r"<!--.*?-->", blank, text, flags=re.S)
    text = re.sub(r"/\*.*?\*/", blank, text, flags=re.S)
    return re.sub(r"(?m)^\s*//.*$", blank, text) if suffix == ".ts" else text


def check(name, text, types):
    """What `name` may not hold, each with its line."""
    suffix = Path(name).suffix
    text = code(text, suffix)
    rules = dict(NEVER)
    if suffix == ".ts" and name != "wire.ts":
        rules.update(WIRE)
    if suffix == ".css":
        rules["a file it loads"] = r"@import|url\("
    out = []
    for what, rule in rules.items():
        for m in re.finditer(rule, text):
            # `import * as wire` names a module and asserts nothing.
            if what == "a type assertion" and re.search(r"(?m)^(import|export)\b[^;]*$", text[:m.start()].rsplit(";", 1)[-1]):
                continue
            out.append(f"{name}:{text.count(chr(10), 0, m.start()) + 1}: {what}: {m[0].strip()!r}")
    if suffix == ".ts":
        for m in re.finditer(r"\b(?:type|interface|class|enum)\s+(\w+)", text):
            if m[1] in types:
                out.append(f"{name}:{text.count(chr(10), 0, m.start()) + 1}: declares {m[1]}, which the edge's types have")
    return out


def main():
    if len(sys.argv) > 2 or sys.argv[1:2] in (["-h"], ["--help"]):
        sys.exit(__doc__)
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else None
    if out is not None and out.exists():
        sys.exit(f"ares_app: {out} is there already; name a new folder")
    view = VIEW.read_text()
    types = set(re.findall(r"^export type (\w+)", view, flags=re.M))
    files = sorted(p for p in SRC.iterdir())
    bad = [f"{p.name}: not a name a page's file may have" for p in files if not NAME.fullmatch(p.name)]
    for p in files:
        bad += check(p.name, p.read_text(), types)
    if bad:
        sys.exit("ares_app: " + "\n          ".join(bad))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tsc = compiler(d / "npm")
        said = subprocess.run([tsc, "--version"], capture_output=True, text=True, check=True).stdout.split()[-1]
        if said != VERSION:
            sys.exit(f"ares_app: the compiler is {said}; this build pins {VERSION}")
        (d / "src").mkdir()
        for p in files:
            shutil.copyfile(p, d / "src" / p.name)
        (d / "src/view.ts").write_text(view)
        built = subprocess.run(
            [tsc, "--strict", "--noUncheckedIndexedAccess", "--exactOptionalPropertyTypes", "--noImplicitReturns",
             "--noUnusedLocals", "--noUnusedParameters", "--noFallthroughCasesInSwitch", "--verbatimModuleSyntax",
             "--target", "es2024", "--lib", "es2024,dom,dom.iterable,dom.asynciterable", "--types", "",
             "--module", "es2022", "--moduleResolution", "bundler", "--outDir", d / "js",
             *[d / "src" / p.name for p in files if p.suffix == ".ts"]],
            capture_output=True, text=True, cwd=d)
        if built.returncode != 0:
            sys.exit(f"ares_app: the compiler refuses the page\n{built.stdout}{built.stderr}")
        page = {p.name: p.read_bytes() for p in files if p.suffix != ".ts"}
        # view.ts holds types alone, so its module is empty and nothing asks for it.
        page |= {p.name: p.read_bytes() for p in (d / "js").glob("*.js") if p.name != "view.js"}
    lines = ["om-ares app v1", f"view {hashlib.sha256(view.encode()).hexdigest()}"]
    lines += [f"file {hashlib.sha256(b).hexdigest()} {n}" for n, b in sorted(page.items())]
    manifest = ("\n".join(lines) + "\n").encode()
    if out is not None:
        os.umask(0o077)
        out.mkdir(mode=0o700)
        for name, body in {**page, "MANIFEST": manifest}.items():
            (out / name).write_bytes(body)
    print(f"ares_app: {len(page)} files, {sum(map(len, page.values()))} bytes, "
          f"page {hashlib.sha256(manifest).hexdigest()}")


if __name__ == "__main__":
    main()
