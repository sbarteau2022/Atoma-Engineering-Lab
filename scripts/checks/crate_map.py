#!/usr/bin/env python3
"""Crate inventory and code graph of the workspace, generated from the tree (ONE_MIND.md §3.3.1).

Prints a markdown map: one SITREP per crate (size, purpose, features, binaries, risk counts,
who it depends on and who depends on it) and the graph the integration boundaries are decided from,
at two levels:

  * crates: the workspace DAG (normal and dev edges), drawn as mermaid, transitively reduced;
  * units: a crate's top-level modules, and one level deeper for a module that is a folder
    (`om_harness::ir::harness`). For each unit: its lines, which other units of the same crate it
    names, and which other crates name it. A unit no other unit of its crate names, used by at most
    one other crate, is a split candidate; a call from the crate's own root or binaries is shown beside it.

Everything comes from the files in git: `cargo metadata --no-deps` for the crate edges, the source for
the unit edges. Paths are read from code with comments and strings stripped, through use trees, renames,
modules brought in by `use`, `self::`, `super::` (counted from the enclosing inline module) and `pub use` in
any module file, also one that re-exports another workspace crate; where two `cfg` arms re-export one name,
both targets count. Not read: bare names a glob brought in (`use super::*` in a test file), method calls,
paths a macro builds, and a source file of another crate compiled in with `#[path]` or `include!`. This is a reading of the code, not a compiler: where it is wrong the fix is here.

A split candidate is only a place to look. It says nothing about `pub(crate)` items, sealed traits or tests
that reach into the parent; those decide whether the cut compiles (ONE_MIND.md §3.3.1 has a case).

The map is not committed: a committed copy would be stale after the next edit and would make every
open pull request conflict on it. The gate's scope job prints it into the run summary and keeps the
JSON as the run's artifact `crate-map-<name of the change>` (scripts/ci/tested.py), so each run carries
the map of its own tree.

  python3 -I -B scripts/checks/crate_map.py          # the map, markdown, on stdout
  python3 -I -B scripts/checks/crate_map.py --json   # the same data as JSON (the interactive map)

Which part a crate is in and what its shipped code may use is read from crate_domains.toml; a crate in
no part or two, or a normal or build dependency its part may not have, exits 2. So does a package in Cargo.lock
that is no workspace crate and depends on one, however many steps away: such an edge would cross the parts
unseen. The gate builds with `--locked`, so a lock that does not match the manifests fails there. And so does a
crate that names another's items only through the re-export of a third: scope.py tests direct dependents, so it
must be one. And so does a `test-seam` feature that a served build could have: one that is on by default, or
that a normal or build dependency or another feature turns on. Only a dev-dependency may.

Provenance: written in this repository (2026-12-24). Consumer: the scope job of the CI gate.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIMITS = ROOT / "scripts" / "checks" / "crate_limits.toml"

DOMAINS = ROOT / "scripts" / "checks" / "crate_domains.toml"

IDENT = r"[A-Za-z_][A-Za-z0-9_]*"


def die(msg: str) -> None:
    print(f"crate_map: {msg}", file=sys.stderr)
    sys.exit(2)


def git_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "*.rs"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.split()


def raw_prefix(text: str, i: int) -> bool:
    """True when the `r` at i starts a raw string: not the tail of a name, `br"` and `cr"` allowed."""
    if i and text[i - 1] in "bc":
        i -= 1
    return i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")


def strip_comments(text: str) -> str:
    """Drop // and /* */ comments and the bodies of string literals, keep line count."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if text.startswith("/*", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
        elif c == "r" and re.match(r'r#*"', text[i:i + 70] or "") and raw_prefix(text, i):
            m = re.match(r'r(#*)"', text[i:])
            close = '"' + m.group(1)
            j = text.find(close, i + len(m.group(0)))
            j = n if j < 0 else j + len(close)
            out.append('""' + "\n" * text.count("\n", i, j))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append('""' + "\n" * text.count("\n", i, j))
            i = j + 1
        elif c == "'" and re.match(r"'(\\.|[^\\'])'", text[i:i + 12]):
            m = re.match(r"'(\\.[^']*|[^\\'])'", text[i:])
            out.append("' '")
            i += len(m.group(0))
        else:
            out.append(c)
            i += 1
    return "".join(out)


TEST_ATTR = re.compile(r"#\s*\[\s*cfg\s*\(\s*(?:test\s*\)|all\s*\(\s*test\b[^\]]*\))\s*\]")


ITEM_START = re.compile(r"\s*(?:#\s*\[[^\]]*\]\s*)*(?:pub\b|fn\b|mod\b|use\b|impl\b|struct\b|enum\b|union\b|trait\b|const\b|static\b"
                        r"|type\b|unsafe\b|async\b|extern\b|macro_rules\b|let\b)")


def item_end(code: str, i: int) -> int:
    """The index just after the item that starts at i: its `;`, or the brace that closes its first `{`.

    A field, a variant or an argument ends at its comma; an item does not (`fn f<A, B>()`)."""
    depth, n = 0, len(code)
    item = ITEM_START.match(code, i)
    while i < n:
        c = code[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
            if depth < 0:
                return i
        elif c == ";" and depth == 0:
            return i + 1
        elif c == "{" and depth == 0:
            braces = 0
            while i < n:
                braces += {"{": 1, "}": -1}.get(code[i], 0)
                i += 1
                if braces == 0:
                    return i
            return n
        elif depth == 0 and (c == "}" or (c == "," and not item)):
            return i
        i += 1
    return n


def without_tests(code: str) -> str:
    """`code` (stripped) with every item under `#[cfg(test)]` or `#[cfg(all(test, ..))]` blanked out."""
    out, at = [], 0
    for m in TEST_ATTR.finditer(code):
        if m.start() < at:
            continue
        end = item_end(code, m.end())
        out.append(code[at:m.start()])
        out.append(re.sub(r"[^\n]", " ", code[m.start():end]))
        at = end
    return "".join(out) + code[at:]


def use_tree(s: str, i: int) -> list[tuple[list[str], str | None]]:
    """The paths written at s[i:], through `{..}` groups, `*` and `as`: (segments, rename)."""
    segs: list[str] = []
    while True:
        while i < len(s) and s[i].isspace():
            i += 1
        if s.startswith("{", i):
            depth, k, start, out = 1, i + 1, i + 1, []
            while k < len(s) and depth:
                c = s[k]
                depth += {"{": 1, "}": -1}.get(c, 0)
                if (c == "," and depth == 1) or depth == 0:
                    if s[start:k].strip():
                        out += [(segs + (p if p != ["self"] else []), a) for p, a in use_tree(s[start:k], 0)]
                    start = k + 1
                k += 1
            return out
        if s.startswith("*", i):
            return [(segs + ["*"], None)]
        m = re.compile(IDENT).match(s, i)
        if not m:
            return [(segs, None)] if segs else []
        if m.group(0) == "self" and segs:
            i = m.end()
        else:
            segs = segs + [m.group(0)]
            i = m.end()
        m = re.compile(r"\s*::\s*(?=[A-Za-z_{*])").match(s, i)
        if m:
            i = m.end()
            continue
        m = re.compile(r"\s+as\s+(" + IDENT + r")").match(s, i)
        return [(segs, m.group(1) if m else None)]


def inline_mods(code: str) -> list[tuple[int, int, str]]:
    """(start, end, name) of every inline `mod name { .. }`."""
    return [(m.end(), item_end(code, m.start()), m.group(1))
            for m in re.finditer(r"\bmod\s+(" + IDENT + r")\s*\{", code)]


PUB_USE = re.compile(r"\bpub(?:\s*\([^)]*\))?\s+use\s+(?:::)?")


def used_here(name: str, code: str) -> bool:
    """True when `code` names the type `name`, or calls the function `name`."""
    call = "" if name[:1].isupper() else r"\s*(?:\(|::)"
    return bool(re.search(r"(?<![A-Za-z0-9_.])(?<!fn )(?<!mod )" + re.escape(name) + r"(?![A-Za-z0-9_])" + call, code))


def paths_in(code: str, here: list[str], children: set[str], idents: dict[str, str], own: str | None,
             reexports: bool = False, bound: dict[str, tuple[str, list[str]]] | None = None) -> list[tuple[str, list[str]]]:
    """Every path in `code`, a file whose module is `here`, as (crate, absolute segments in it).

    `children` are the file modules directly under `here` (a bare `child::x` starts there), `idents` the
    library names of the workspace crates, `own` this file's crate (None for a file outside src/, whose
    `crate::` is not the library), `bound` the modules a `use` of this file brought in, by name. The path
    of a `pub use` is left out unless `reexports` or this file itself uses the name: a re-export is not a use."""
    mods, bound = inline_mods(code), bound or {}
    pubs = [(m.start(), m.end(), code.find(";", m.start())) for m in PUB_USE.finditer(code)]
    skip = [] if reexports else [(a, b) for a, _, b in pubs]
    out: list[tuple[str, list[str]]] = []
    if pubs and not reexports:
        rest, at = [], 0
        for a, _, b in pubs:
            rest.append(code[at:a])
            at = b
        rest = "".join(rest) + code[at:]
        for a, start, _ in pubs:
            inside = [n for x, y, n in mods if x <= a < y]
            for segs, alias in use_tree(code, start):
                if segs[-1] != "*" and used_here(alias or segs[-1], rest):
                    got = absolute(segs, here + inside, children if not inside else set(), idents, own)
                    if got and got[0]:
                        out.append(got)
    done = 0  # the end of the last `{..}` group read: its paths are not read again on their own
    for m in re.finditer(r"(?<![A-Za-z0-9_:.$'])(" + IDENT + r")\s*::\s*(?=[A-Za-z_{*])", code):
        if m.start() < done or any(a <= m.start() < b for a, b in skip):
            continue
        head, at = m.group(1), m.start()
        inside = [n for a, b, n in mods if a <= at < b]
        known = head in ("crate", "self", "super") or head in idents or (head in children and not inside)
        if not known and head not in bound:
            continue
        g = re.compile(r"(?:" + IDENT + r"\s*::\s*)+\{").match(code, at)
        if g:
            done = item_end(code, g.end() - 1)
        for segs, _ in use_tree(code, at):
            got = (absolute(segs, here + inside, children if not inside else set(), idents, own) if known
                   else (bound[head][0], bound[head][1] + segs[1:]))
            if got and got[0]:
                out.append(got)
    return out


def absolute(segs: list[str], here: list[str], children: set[str], idents: dict[str, str], own: str | None) -> tuple[str | None, list[str]] | None:
    """(crate, segments from its root) of a path written in module `here`, or None when it is not a path we know."""
    if not segs:
        return None
    if segs[0] == "crate":
        return own, segs[1:]
    if segs[0] in ("self", "super"):
        base, k = list(here), 0
        while k < len(segs) and segs[k] in ("self", "super"):
            if segs[k] == "super":
                if not base:
                    return None
                base.pop()
            k += 1
        return own, base + segs[k:]
    if segs[0] in children:
        return own, here + segs
    if segs[0] in idents:
        return idents[segs[0]], segs[1:]
    return None


ITEM = re.compile(r"\bpub\s+(?:const\s+|unsafe\s+|async\s+|extern\s+\"\"\s+)*(?:struct|enum|union|trait|fn|const|static|type)\s+(?:mut\s+)?(" + IDENT + r")")


class Modules:
    """The file modules of every crate, what each defines and what each re-exports."""

    def __init__(self, idents: dict[str, str]):
        self.idents = idents
        self.mods: dict[str, set[tuple[str, ...]]] = defaultdict(set)
        self.defs: dict[tuple[str, tuple[str, ...]], set[str]] = defaultdict(set)
        self.reexp: dict[tuple[str, tuple[str, ...]], dict[str, list[tuple[str, list[str]]]]] = defaultdict(dict)
        self.globs: dict[tuple[str, tuple[str, ...]], list[tuple[str, list[str]]]] = defaultdict(list)

    def children(self, crate: str, here: list[str]) -> set[str]:
        return {m[-1] for m in self.mods[crate] if m and list(m[:-1]) == here}

    def read(self, crate: str, here: list[str], code: str) -> None:
        """Record what the file of module `here` defines and re-exports (`code` without tests)."""
        key = (crate, tuple(here))
        self.defs[key] |= set(ITEM.findall(code))
        kids, inline = self.children(crate, here), inline_mods(code)
        for m in PUB_USE.finditer(code):
            if any(a <= m.start() < b for a, b, _ in inline):
                continue
            for segs, alias in use_tree(code, m.end()):
                got = absolute(segs, here, kids, self.idents, crate)
                if not got:
                    continue
                if segs[-1] == "*":
                    self.globs[key].append((got[0], got[1][:-1]))
                else:
                    self.reexp[key].setdefault(alias or segs[-1], []).append(got)

    def homes(self, crate: str, segs: list[str], depth: int = 0) -> list[tuple[str, tuple[str, ...], list[str]]]:
        """Where the path leads, through re-exports: (crate, module, what is left of the path in that module).

        More than one answer when `cfg` arms re-export one name from different modules."""
        here: tuple[str, ...] = ()
        for k, s in enumerate(segs):
            key = (crate, here)
            if here + (s,) in self.mods[crate]:
                here += (s,)
                continue
            if depth < 8 and s in self.reexp[key]:
                return [h for c, p in self.reexp[key][s] for h in self.homes(c, p + segs[k + 1:], depth + 1)]
            if depth < 8 and s not in self.defs[key]:
                for c, p in self.globs[key]:
                    for tc, tm, _ in self.homes(c, p, depth + 1):
                        if s in self.defs[(tc, tm)] or s in self.reexp[(tc, tm)] or tm + (s,) in self.mods[tc]:
                            return self.homes(tc, list(tm) + segs[k:], depth + 1)
            return [(crate, here, segs[k:])]
        return [(crate, here, [])]

    def bound(self, crate: str | None, here: list[str], code: str) -> dict[str, tuple[str, list[str]]]:
        """The modules a plain `use` of this file brings in, by the name it gives them."""
        out: dict[str, tuple[str, list[str]]] = {}
        kids, inline = self.children(crate, here) if crate else set(), inline_mods(code)
        for m in re.finditer(r"(?<![A-Za-z0-9_])use\s+(?:::)?(?=[A-Za-z_{])", code):
            inside = [n for a, b, n in inline if a <= m.start() < b]
            for segs, alias in use_tree(code, m.end()):
                got = absolute(segs, here + inside, kids if not inside else set(), self.idents, crate)
                if not got or not got[0] or segs[-1] == "*":
                    continue
                c, mod, left = self.homes(*got)[0]
                if not left and (alias or segs[-1]) not in ("self", "super", "crate"):
                    out[alias or segs[-1]] = (c, list(mod))
        return out


def load_crates() -> dict:
    meta = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline"],
                                     cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True).stdout)
    ws = {p["name"]: p["version"] for p in meta["packages"]}
    bad = outside_edges(tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8")), ws)
    if bad:
        die("\n  ".join(["the crate graph has an edge the parts cannot see:"] + bad))
    bad = seam_edges(meta["packages"], ws)
    if bad:
        die("\n  ".join(["a test seam can reach a served build:"] + bad))
    crates = {}
    for p in meta["packages"]:
        d = sorted({x["name"] for x in p["dependencies"] if x["name"] in ws and x.get("kind") != "dev"})
        dd = sorted({x["name"] for x in p["dependencies"] if x["name"] in ws and x.get("kind") == "dev"} - set(d) - {p["name"]})
        ext = sorted({x["name"] for x in p["dependencies"] if x["name"] not in ws and x.get("kind") != "dev"})
        bins = sorted(t["name"] for t in p["targets"] if "bin" in t["kind"])
        crates[p["name"]] = {
            "dir": Path(p["manifest_path"]).parent.relative_to(ROOT),
            "deps": d, "dev": dd, "ext": ext, "bins": bins,
            "features": sorted(k for k in p["features"] if k != "default"),
            "default": p["features"].get("default", []),
        }
    return crates


def outside_edges(lock: dict, members: dict[str, str]) -> list[str]:
    """Packages of the lock that are no workspace crate and depend on one: an edge the manifests here do not show.

    The lock holds every step of such a chain, whatever made it: a path crate, a patch, a cargo config. A crate is
    its name and version (`members`): a lock may hold a second package of one name, and says the version where it does."""
    out = []
    for p in lock.get("package", []):
        if "source" not in p and members.get(p["name"]) == p.get("version"):
            continue
        for x in sorted(p.get("dependencies", [])):
            name, *rest = x.split()
            if name in members and (not rest or rest == [members[name]]):
                out.append(f"{p['name']} is outside the workspace and depends on {name}: no part can be checked through it")
    return out


SEAM = "test-seam"


def seam_edges(packages: list[dict], members: dict[str, str]) -> list[str]:
    """Ways a crate's `test-seam` feature could be on outside a test build.

    The feature holds what only a test may build: a gate that admits every plan, a store that fails when told to.
    A dev-dependency may turn it on (cargo then adds it only to builds of tests). Refused: a normal or build
    dependency that turns it on, and any feature that turns on a seam, its own crate's or another's (`default`
    is one such feature): a feature is not `dev` or `normal`, so it reaches every build that names it."""
    out = []
    for p in packages:
        for f, turns in sorted(p.get("features", {}).items()):
            for t in turns:
                if t.split("/")[-1] == SEAM:
                    out.append(f"{p['name']}: the feature {f} turns on {t}")
        for x in p["dependencies"]:
            if x["name"] in members and x.get("kind") != "dev" and SEAM in x.get("features", []):
                out.append(f"{p['name']} turns on {SEAM} of {x['name']} in a {x.get('kind') or 'normal'} dependency: "
                           f"only a dev-dependency may")
    return out


def hidden_edges(crates: dict, named: dict[tuple[str, str], set[str]]) -> list[str]:
    """Crates that name another crate's items only through the re-export of a third: `named` holds, for a pair
    (crate, crate that defines the item), the crates whose paths it is named by.

    CI tests a changed crate and its direct dependents, so an edit there would not test the crate that uses it."""
    return [f"{c} names items of {home} through {', '.join(sorted(via))} and does not depend on {home}: "
            f"an edit to {home} would not test {c}"
            for (c, home), via in sorted(named.items()) if home not in [c] + crates[c]["deps"] + crates[c]["dev"]]


def check_domains(crates: dict, domains: dict) -> dict[str, str]:
    """The part each crate is in; dies on a crate in no part or two, or an edge against `may_use`."""
    part: dict[str, str] = {}
    bad = []
    for d, spec in domains.items():
        for u in spec["may_use"]:
            if u not in domains:
                bad.append(f"[{d}] may_use names no part: {u}")
        for c in spec["crates"]:
            if c not in crates:
                bad.append(f"[{d}] names a crate that is not in the workspace: {c}")
            if c in part:
                bad.append(f"{c} is in two parts: {part[c]} and {d}")
            part[c] = d
    bad += [f"{c} is in no part of crate_domains.toml" for c in crates if c not in part]
    # A named crossing: one crate of a part may use one crate of a part it otherwise may not, with
    # its reason. A crossing nothing uses is refused, so the list never outlives the edge.
    crossings: set[tuple[str, str]] = set()
    for d, spec in domains.items():
        for x in spec.get("crossings", []):
            if not x.get("why"):
                bad.append(f"[{d}] a crossing gives no reason: {x.get('from')} -> {x.get('to')}")
            if part.get(x.get("from")) != d:
                bad.append(f"[{d}] a crossing's crate is not in this part: {x.get('from')}")
            elif x.get("to") not in crates[x["from"]]["deps"]:
                bad.append(f"[{d}] a crossing no dependency uses: {x.get('from')} -> {x.get('to')}")
            crossings.add((x.get("from"), x.get("to")))
    for c, d in crates.items():
        for x in d["deps"]:
            a, b = part.get(c), part.get(x)
            if a and b and a != b and b not in domains[a]["may_use"] and (c, x) not in crossings:
                bad.append(f"{c} ({a}) depends on {x} ({b}), which [{a}] may not use")
    if bad:
        die("\n  ".join(["the crate graph breaks scripts/checks/crate_domains.toml:"] + bad))
    return part


def unit_of(rel: Path) -> str | None:
    """src/a.rs -> a; src/a/mod.rs -> a; src/a/b.rs -> a::b; src/a/b/c.rs -> a::b; lib.rs/main.rs -> None."""
    parts = list(rel.parts)
    if parts[0] != "src":
        return None
    parts = parts[1:]
    if len(parts) == 1:
        stem = parts[0][:-3]
        return None if stem in ("lib", "main") else stem
    if parts[0] == "bin":
        return "bin"
    if len(parts) == 2:
        stem = parts[1][:-3]
        return parts[0] if stem == "mod" else f"{parts[0]}::{stem}"
    return f"{parts[0]}::{parts[1].removesuffix('.rs')}"


def module_path(rel: Path) -> list[str] | None:
    """The module path of a source file: src/a/b.rs -> [a, b]; src/a/mod.rs -> [a]; lib.rs -> []."""
    parts = list(rel.parts)
    if parts[0] != "src" or (len(parts) > 1 and parts[1] == "bin"):
        return None
    parts = parts[1:]
    last = parts[-1][:-3]
    if last in ("lib", "main", "mod"):
        return parts[:-1]
    return parts[:-1] + [last]


def main() -> None:
    for a in sys.argv[1:]:
        if a != "--json":
            die(f"unknown argument {a}")
    crates = load_crates()
    domains = tomllib.loads(DOMAINS.read_text(encoding="utf-8"))
    part = check_domains(crates, domains)
    files = git_files()
    ident_crate = {c.replace("-", "_"): c for c in crates}

    # Files that are modules declared under #[cfg(test)] (`#[cfg(test)] mod x;`) are test code.
    test_mods: set[str] = set()
    for f in files:
        if f.endswith(".rs") and "/src/" in f:
            t = (ROOT / f).read_text(encoding="utf-8", errors="replace")
            base = Path(f).parent if Path(f).name in ("lib.rs", "main.rs", "mod.rs") else Path(f).with_suffix("")
            for m in re.finditer(TEST_ATTR.pattern + r"\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([a-z]+\))?\s+)?mod\s+(" + IDENT + r")\s*;", t):
                test_mods.add(str(base / (m.group(1) + ".rs")))
                test_mods.add(str(base / m.group(1) / "mod.rs"))

    def is_test_file(crate: str, rel: Path) -> bool:
        return str(crates[crate]["dir"] / rel) in test_mods

    src: dict[str, dict[str, str]] = defaultdict(dict)  # crate -> relpath -> stripped text
    shipped: dict[str, dict[str, str]] = defaultdict(dict)  # the same without test items, src/ only
    raw_lines: dict[str, dict[str, int]] = defaultdict(dict)
    risk = defaultdict(lambda: defaultdict(int))
    for f in files:
        if not f.endswith(".rs"):
            continue
        owners = [c for c in crates if crates[c]["dir"] in Path(f).parents]
        if not owners:
            continue
        crate = max(owners, key=lambda c: len(crates[c]["dir"].parts))
        rel = Path(f).relative_to(crates[crate]["dir"])
        text = (ROOT / f).read_text(encoding="utf-8", errors="replace")
        raw_lines[crate][str(rel)] = text.count("\n")
        code = strip_comments(text)
        src[crate][str(rel)] = code
        if rel.parts[0] == "src" and not is_test_file(crate, rel):
            prod = shipped[crate][str(rel)] = without_tests(code)
            r = risk[crate]
            r["unwrap"] += len(re.findall(r"\.unwrap\(\)", prod))
            r["expect"] += len(re.findall(r"\.expect\(", prod))
            r["panic"] += len(re.findall(r"\b(panic|unreachable|todo|unimplemented)!\(", prod))
            r["unsafe"] += len(re.findall(r"\bunsafe\b", prod))

    empty = [c for c in crates if not shipped[c]]
    if empty:
        die(f"no Rust source in git for {', '.join(empty)}: its numbers would read as zero")

    modules = Modules(ident_crate)
    for c in crates:
        for rel in src[c]:
            mp = module_path(Path(rel))
            if mp is not None:
                modules.mods[c] |= {tuple(mp[:k]) for k in range(1, len(mp) + 1)}
    for c in crates:
        for rel, code in shipped[c].items():
            mp = module_path(Path(rel))
            if mp is not None:
                modules.read(c, mp, code)

    units: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    test_units: dict[str, set] = defaultdict(set)
    for c in crates:
        for rel, n in raw_lines[c].items():
            u = unit_of(Path(rel))
            if u:
                units[c][u] += n
                if is_test_file(c, Path(rel)):
                    test_units[c].add(u)

    def unit(mod: tuple[str, ...]) -> str:
        return "::".join(mod[:2]) or "(root)"

    def read_paths(c: str, rel: str, code: str, reexports: bool = False) -> list[tuple[str, list[str]]]:
        mp = module_path(Path(rel))
        own = c if mp is not None else None
        return paths_in(code, mp or [], modules.children(c, mp) if own else set(), ident_crate, own, reexports,
                        modules.bound(own, mp or [], code))

    intra = defaultdict(lambda: defaultdict(set))   # crate -> unit -> units it names
    inbound = defaultdict(lambda: defaultdict(set))  # crate -> unit -> crates that name it
    for c in crates:
        for rel, code in src[c].items():
            top = Path(rel).parts[0]
            u = f"({top})" if top != "src" else unit_of(Path(rel)) or ("(main)" if Path(rel).name == "main.rs" else "(root)")
            for other, p in read_paths(c, rel, code):
                for home, mod, _ in modules.homes(other, p):
                    t = unit(mod)
                    if home != c:
                        inbound[home][t].add(c)
                    elif t not in (u, "(root)") and not (u.split("::")[0] == t.split("::")[0] and "::" not in t and "::" in u):
                        intra[c][u].add(t)

    named = defaultdict(set)  # (crate, crate that defines the item) -> the crates it is named by, tests included
    for c in crates:
        for rel, code in src[c].items():
            for other, p in read_paths(c, rel, code, reexports=True):
                if other in crates[c]["deps"] + crates[c]["dev"]:
                    for home, _, _ in modules.homes(other, p):
                        named[(c, home)].add(other)
    bad = hidden_edges(crates, named)
    if bad:
        die("\n  ".join(["a crate is used through another's re-export:"] + bad))

    # What a crate names of each dependency in shipped code: the weight of the edge. One entry an item, by the
    # module that defines it, however often and by whatever path it is named; a module only where nothing in it is.
    imports = defaultdict(lambda: defaultdict(set))
    for c in crates:
        for rel, code in shipped[c].items():
            for other, p in read_paths(c, rel, code, reexports=True):
                if other in crates[c]["deps"] and p:
                    home, mod, left = modules.homes(other, p)[0]
                    at = ([] if home == other else [home.replace("-", "_")]) + list(mod)
                    imports[c][other].add("::".join(at + left[:1]))
        for other, names in imports[c].items():
            imports[c][other] = {n for n in names if not any(m.startswith(n + "::") for m in names)}

    def thin(c: str, x: str) -> bool:
        return x != "om-ir" and len(imports[c][x]) <= 2 and not any(n.endswith("*") for n in imports[c][x])

    lim = tomllib.loads(LIMITS.read_text(encoding="utf-8")) if LIMITS.exists() else {}

    rev = defaultdict(set)
    for c, d in crates.items():
        for x in d["deps"] + d["dev"]:
            rev[x].add(c)

    def closure(n):
        s, st = set(), [n]
        while st:
            for r in rev[st.pop()]:
                if r not in s:
                    s.add(r)
                    st.append(r)
        return s - {n}

    crate_json: dict = {}
    order = sorted(crates, key=lambda c: (-len(closure(c)), c))
    L = []
    w = L.append
    w("# Crate map: inventory, SITREP per crate, and the code graph")
    w("")
    w("Generated from the files in git (`cargo metadata --no-deps` and the Rust source with comments and strings")
    w("removed). Measured times are not here (they are not a property of the tree); ONE_MIND.md §3.3.1 has them.")
    w("Method and limits: the docstring of `scripts/checks/crate_map.py`.")
    w("")
    w("## 1. Inventory")
    w("")
    w("Rows run from the crate the most crates depend on (directly or not). *src* counts every line of `src/**/*.rs`;")
    w("*tests* every line under `tests/`. Risk counts are in non-test code (items under `#[cfg(test)]` left out).")
    w("")
    w("| crate | src | tests | units | dependents (all) | deps | ext deps | unwrap | expect | panic-like | unsafe | limit |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    tot = defaultdict(int)
    for c in order:
        s = sum(n for r, n in raw_lines[c].items() if r.startswith("src/"))
        t = sum(n for r, n in raw_lines[c].items() if r.startswith("tests/"))
        r = risk[c]
        lm = lim.get(c, {}).get("src_lines", "")
        flag = f"{lm}" + (" **over**" if lm and s > int(lm) else (f" ({100*s//int(lm)}%)" if lm else ""))
        w(f"| {c} | {s} | {t} | {len(units[c])} | {len(rev[c])} ({len(closure(c))}) | {len(crates[c]['deps'])} | "
          f"{len(crates[c]['ext'])} | {r['unwrap']} | {r['expect']} | {r['panic']} | {r['unsafe']} | {flag} |")
        for k, v in (("src", s), ("tests", t), ("unwrap", r["unwrap"]), ("expect", r["expect"]),
                     ("panic", r["panic"]), ("unsafe", r["unsafe"])):
            tot[k] += v
    w(f"| **total** | {tot['src']} | {tot['tests']} | | | | | {tot['unwrap']} | {tot['expect']} | {tot['panic']} | {tot['unsafe']} | |")
    w("")

    w("## 2. The parts, and what crosses between them")
    w("")
    w("Declared in `scripts/checks/crate_domains.toml`; this script fails on an edge that a part may not have.")
    w("")
    w("| part | crates | src | edges inside | uses |")
    w("|---|---:|---:|---:|---|")
    for d, spec in domains.items():
        cross = defaultdict(int)
        for c in spec["crates"]:
            for x in crates[c]["deps"]:
                cross[part[x]] += 1
        lines = sum(n for c in spec["crates"] for r, n in raw_lines[c].items() if r.startswith("src/"))
        inside = cross.pop(d, 0)
        w(f"| {d} | {len(spec['crates'])} | {lines} | {inside} | "
          f"{', '.join(f'{k} ({v} edges)' for k, v in sorted(cross.items())) or '—'} |")
    w("")
    w("Thin edges (a normal dependency kept for one or two names, `om-ir` aside): " + "; ".join(
        f"{c} → {x} ({', '.join(sorted(imports[c][x])) or 'nothing named'})"
        for c in sorted(crates) for x in crates[c]["deps"] if thin(c, x)) + ".")
    w("")

    # crate DAG, transitively reduced
    w("## 3. Crate DAG")
    w("")
    w("An arrow `a --> b` means a depends on b (normal dependency); dotted is dev-only. Edges implied by a longer")
    w("path are left out (transitive reduction), so the drawing shows layers; section 4 lists every edge.")
    w("")
    w("```mermaid")
    w("flowchart BT")

    def reach(a, b, skip):
        st, seen = [x for x in crates[a]["deps"] if (a, x) != skip], set()
        while st:
            x = st.pop()
            if x == b:
                return True
            if x not in seen:
                seen.add(x)
                st.extend(crates[x]["deps"])
        return False

    for c in sorted(crates):
        nid = c.replace("-", "_")
        w(f"  {nid}[{c}]")
    for c in sorted(crates):
        for d in crates[c]["deps"]:
            if not reach(c, d, (c, d)):
                w(f"  {c.replace('-', '_')} --> {d.replace('-', '_')}")
        for d in crates[c]["dev"]:
            w(f"  {c.replace('-', '_')} -.-> {d.replace('-', '_')}")
    w("```")
    w("")

    w("## 4. SITREP per crate")
    w("")
    for c in order:
        d = crates[c]
        lib = src[c].get("src/lib.rs") or src[c].get("src/main.rs") or ""
        rawlib = (ROOT / d["dir"] / ("src/lib.rs" if (ROOT / d["dir"] / "src/lib.rs").exists() else "src/main.rs"))
        purpose = ""
        if rawlib.exists():
            docs = []
            for line in rawlib.read_text(encoding="utf-8").splitlines():
                if line.startswith("//!"):
                    docs.append(line[3:].strip())
                    if not docs[-1] and len(docs) > 1:
                        break
                elif docs:
                    break
            purpose = " ".join(x for x in docs if x).strip()
        w(f"### {c}")
        w("")
        w(f"{purpose or '(no crate doc)'}")
        w("")
        w(f"- depends on: {', '.join(d['deps']) or '—'}" + (f"; dev only: {', '.join(d['dev'])}" if d["dev"] else ""))
        w(f"- depended on by: {', '.join(sorted(rev[c])) or '—'}")
        w(f"- third-party: {', '.join(d['ext']) or '—'}")
        if d["features"]:
            w(f"- features: {', '.join(d['features'])}" + (f" (default: {', '.join(d['default'])})" if d["default"] else ""))
        if d["bins"]:
            w(f"- binaries: {', '.join(d['bins'])}")
        big = sorted(((n, r) for r, n in raw_lines[c].items() if r.startswith("src/")), reverse=True)[:3]
        w(f"- largest files: " + ", ".join(f"`{r}` {n}" for n, r in big))
        w("")
        w("| unit | lines | names (same crate) | named by (other crates) |")
        w("|---|---:|---|---|")
        named_by_unit = defaultdict(set)
        for u in units[c]:
            for v in intra[c]:
                if u in intra[c][v]:
                    named_by_unit[u].add(v)
        for u in sorted(units[c], key=lambda u: (-units[c][u], u)):
            outs = sorted(x for x in intra[c].get(u, set()) if x != u)
            inn = sorted(inbound[c].get(u, set()))
            w(f"| `{u}` | {units[c][u]} | {', '.join(outs) or '—'} | {', '.join(inn) or '—'} |")
        root_in = sorted(inbound[c].get("(root)", set()))
        if root_in:
            w(f"| *(crate root)* | | | {', '.join(root_in)} |")
        w("")
        cands = []
        own_root = ("(root)", "(main)", "bin")

        def consider(name: str, members: list[str]) -> None:
            lines = sum(units[c][u] for u in members)
            users = {v for u in members for v in named_by_unit[u] if v not in members}
            ext = {x for u in members for x in inbound[c].get(u, set())}
            if lines < 800 or len(ext) > 1 or any(not v.startswith("(") and v not in own_root for v in users):
                return
            uses = {x for u in members for x in intra[c].get(u, set()) if x not in members}
            cands.append((lines, name, sorted(ext), sorted(users & set(own_root)), sorted(uses)))

        for top in sorted({u.split("::")[0] for u in units[c] if u != "bin"}):
            members = [u for u in units[c] if u == top or u.startswith(top + "::")]
            consider(top + ("/" if len(members) > 1 else ""), members)
            if len(members) > 1:
                for u in members:
                    if u != top and u not in test_units[c]:
                        consider(u, [u])

        def note(ext: list[str], root: list[str], uses: list[str]) -> str:
            who = f"used by {', '.join(ext)}" if ext else "no outside user"
            if root:
                who += f"; {', '.join(root)} of this crate calls it" + (", and it uses the crate: a cycle unless both move" if uses else "")
            return who

        cands.sort(key=lambda x: (-x[0], x[1]))
        if cands:
            w("Split candidates (800+ lines; no other unit of this crate names it; at most one other crate does. "
              "`x/` is a whole folder; whether the cut compiles is not checked): " +
              "; ".join(f"`{u}` {n} lines ({note(e, rt, us)})" for n, u, e, rt, us in cands))
            w("")
        crate_json[c] = {
            "src": sum(n for r, n in raw_lines[c].items() if r.startswith("src/")),
            "tests": sum(n for r, n in raw_lines[c].items() if r.startswith("tests/")),
            "part": part[c], "imports": {x: sorted(v) for x, v in sorted(imports[c].items())},
            "purpose": purpose, "deps": d["deps"], "dev": d["dev"], "ext": d["ext"],
            "features": d["features"], "bins": d["bins"], "risk": dict(risk[c]),
            "limit": int(lim[c]["src_lines"]) if c in lim and "src_lines" in lim[c] else None,
            "units": {u: {"lines": units[c][u],
                          "names": sorted(x for x in intra[c].get(u, set()) if x != u),
                          "named_by_crates": sorted(inbound[c].get(u, set()))}
                      for u in units[c]},
            "candidates": [{"unit": u, "lines": n, "used_by": e, "own_root": rt, "uses": us} for n, u, e, rt, us in cands],
        }
    if "--json" in sys.argv[1:]:
        print(json.dumps(crate_json, indent=1, sort_keys=True))
        return
    text = "\n".join(L) + "\n"
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
