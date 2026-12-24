#!/usr/bin/env python3
"""Crate inventory and code graph of the workspace, generated from the tree (ONE_MIND.md §3.3.1).

Prints a markdown map: one SITREP per crate (size, purpose, features, binaries, risk counts,
who it depends on and who depends on it) and the graph the integration boundaries are decided from,
at two levels:

  * crates: the workspace DAG (normal and dev edges), drawn as mermaid, transitively reduced;
  * units: a crate's top-level modules, and one level deeper for a module that is a folder
    (`om_harness::ir::harness`). For each unit: its lines, which other units of the same crate it
    names, and which other crates name it. A unit no other unit of its crate names, used by at most
    one other crate, is a split candidate (it can become a crate that depends on the rest).

Everything comes from the files in git: `cargo metadata --no-deps` for the crate edges, the source for
the unit edges. Paths are read from code with comments stripped; a path named only in a string is not an
edge. Names re-exported at a crate's root (`pub use unit::Name`) are charged to their unit. `super::` is
resolved from the file it is in. This is a reading of the code, not a compiler: where it is wrong the fix is here.

The map is not committed: a committed copy would be stale after the next edit and would make every
open pull request conflict on it. The gate's scope job prints it into the run summary and keeps the
JSON as the run's `crate-map` artifact, so each main run carries the map of its own tree.

  python3 -I -B scripts/checks/crate_map.py          # the map, markdown, on stdout
  python3 -I -B scripts/checks/crate_map.py --json   # the same data as JSON (the interactive map)

Which part a crate is in and what its shipped code may use is read from crate_domains.toml; a crate in
no part or two, or a normal dependency its part may not have, exits 2.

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
    out = subprocess.run(["git", "ls-files", "crates"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.split()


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
        elif c == "r" and re.match(r'r#*"', text[i:i + 70] or "") and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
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


def first_paths(text: str, head: str) -> list[list[str]]:
    """Every path that starts with `head::`, expanded through `{a, b::c}` groups (first two segments)."""
    paths: list[list[str]] = []

    def group(s: str, start: int, prefix: list[str]) -> int:
        # s[start] is just after '{'; returns index after matching '}'
        i, depth, item = start, 1, ""
        items = []
        while i < len(s) and depth:
            ch = s[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            if depth == 1 and ch == ",":
                items.append(item)
                item = ""
            else:
                item += ch
            i += 1
        items.append(item)
        for it in items:
            it = it.strip()
            if not it:
                continue
            segs = re.findall(IDENT + r"|\{", it)
            names = []
            for sg in segs:
                if sg == "{":
                    break
                names.append(sg)
            if names and names[0] not in ("self", "as"):
                paths.append((prefix + names)[:2] if names else prefix)
            if "{" in it and names:
                k = it.index("{")
                group(it, k + 1, prefix + names)
        return i + 1

    for m in re.finditer(r"(?<![A-Za-z0-9_:])" + re.escape(head) + r"::", text):
        i = m.end()
        rest = text[i:i + 400]
        if rest.startswith("{"):
            group(text, i + 1, [])
            continue
        mm = re.match(r"(" + IDENT + r")(?:::(" + IDENT + r"|\{))?", rest)
        if not mm:
            continue
        p = [mm.group(1)]
        if mm.group(2) and mm.group(2) != "{":
            p.append(mm.group(2))
        elif mm.group(2) == "{":
            group(text, i + mm.end(), [mm.group(1)])
            continue
        paths.append(p)
    return paths


def load_crates() -> dict:
    meta = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline"],
                                     cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    ws = {p["name"] for p in meta["packages"]}
    crates = {}
    for p in meta["packages"]:
        d = sorted({x["name"] for x in p["dependencies"] if x["name"] in ws and x.get("kind") is None})
        dd = sorted({x["name"] for x in p["dependencies"] if x["name"] in ws and x.get("kind") == "dev"} - set(d) - {p["name"]})
        ext = sorted({x["name"] for x in p["dependencies"] if x["name"] not in ws and x.get("kind") is None})
        bins = sorted(t["name"] for t in p["targets"] if "bin" in t["kind"])
        crates[p["name"]] = {
            "dir": Path(p["manifest_path"]).parent.relative_to(ROOT),
            "deps": d, "dev": dd, "ext": ext, "bins": bins,
            "features": sorted(k for k in p["features"] if k != "default"),
            "default": p["features"].get("default", []),
        }
    return crates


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
    for c, d in crates.items():
        for x in d["deps"]:
            a, b = part.get(c), part.get(x)
            if a and b and a != b and b not in domains[a]["may_use"]:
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
    names = set(crates)
    lib_ident = {c: c.replace("-", "_") for c in crates}
    ident_crate = {v: k for k, v in lib_ident.items()}

    # Files that are modules declared under #[cfg(test)] (`#[cfg(test)] mod x;`) are test code.
    test_mods: set[str] = set()
    for f in files:
        if f.endswith(".rs") and "/src/" in f:
            t = (ROOT / f).read_text(encoding="utf-8", errors="replace")
            base = Path(f).parent if Path(f).name in ("lib.rs", "main.rs", "mod.rs") else Path(f).with_suffix("")
            for m in re.finditer(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([a-z]+\))?\s+)?mod\s+(" + IDENT + r")\s*;", t):
                test_mods.add(str(base / (m.group(1) + ".rs")))
                test_mods.add(str(base / m.group(1) / "mod.rs"))

    def is_test_file(crate: str, rel: Path) -> bool:
        return str(crates[crate]["dir"] / rel) in test_mods

    src: dict[str, dict[str, str]] = defaultdict(dict)  # crate -> relpath -> stripped text
    raw_lines: dict[str, dict[str, int]] = defaultdict(dict)
    risk = defaultdict(lambda: defaultdict(int))
    for f in files:
        if not f.endswith(".rs"):
            continue
        parts = Path(f).parts
        if len(parts) < 3 or parts[0] != "crates":
            continue
        crate = next((c for c in crates if str(crates[c]["dir"]) == "/".join(parts[:2])), None)
        if crate is None:
            continue
        rel = Path(*parts[2:])
        text = (ROOT / f).read_text(encoding="utf-8", errors="replace")
        raw_lines[crate][str(rel)] = text.count("\n")
        code = strip_comments(text)
        src[crate][str(rel)] = code
        if rel.parts[0] == "src" and not is_test_file(crate, rel):
            prod = re.split(r"#\[cfg\(test\)\]", code, maxsplit=1)[0]
            r = risk[crate]
            r["unwrap"] += len(re.findall(r"\.unwrap\(\)", prod))
            r["expect"] += len(re.findall(r"\.expect\(", prod))
            r["panic"] += len(re.findall(r"\b(panic|unreachable|todo|unimplemented)!\(", prod))
            r["unsafe"] += len(re.findall(r"\bunsafe\b", prod))

    # Root re-exports: name -> unit
    reexp: dict[str, dict[str, str]] = defaultdict(dict)
    for c in crates:
        lib = src[c].get("src/lib.rs", "")
        for m in re.finditer(r"pub\s+use\s+(?:self::|crate::)?(" + IDENT + r")::([^;]+);", lib):
            unit = m.group(1)
            for nm in re.findall(IDENT, m.group(2)):
                if nm not in ("self", "as", "crate"):
                    reexp[c][nm] = unit

    units: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    test_units: dict[str, set] = defaultdict(set)
    for c in crates:
        for rel, n in raw_lines[c].items():
            u = unit_of(Path(rel))
            if u:
                units[c][u] += n
                if is_test_file(c, Path(rel)):
                    test_units[c].add(u)

    def resolve(c: str, path: list[str]) -> str | None:
        top = path[0]
        if top in reexp[c] and not any(u == top or u.startswith(top + "::") for u in units[c]):
            top_unit = reexp[c][top]
            return top_unit
        if len(path) > 1 and f"{top}::{path[1]}" in units[c]:
            return f"{top}::{path[1]}"
        if top in units[c]:
            return top
        if any(u.startswith(top + "::") for u in units[c]):
            return top + "::*"
        return None

    intra = defaultdict(lambda: defaultdict(set))   # crate -> unit -> units it names
    inbound = defaultdict(lambda: defaultdict(set))  # crate -> unit -> crates that name it
    for c in crates:
        for rel, code in src[c].items():
            u = unit_of(Path(rel)) or "(root)"
            if Path(rel).parts[0] != "src":
                u = "(tests)" if Path(rel).parts[0] == "tests" else f"({Path(rel).parts[0]})"
            mp = module_path(Path(rel))
            rel_paths = list(first_paths(code, "crate"))
            if mp is not None:
                for m in re.finditer(r"(?<![A-Za-z0-9_:])((?:super::)+)(" + IDENT + r")(?:::(" + IDENT + r"))?", code):
                    up = m.group(1).count("super::")
                    base = mp[:-up] if up <= len(mp) else None
                    if base is None:
                        continue
                    rel_paths.append((base + [m.group(2)] + ([m.group(3)] if m.group(3) else []))[:2] if base == [] else (base + [m.group(2)])[:2])
            for p in rel_paths:
                t = resolve(c, p)
                if t and t != u and not (t.endswith("::*") and u.startswith(t[:-3])):
                    if not (u.split("::")[0] == t.split("::")[0] and "::" not in t and "::" in u):
                        intra[c][u].add(t)
            for ident, other in ident_crate.items():
                if other == c or ident + "::" not in code:
                    continue
                for p in first_paths(code, ident):
                    t = resolve(other, p) or "(root)"
                    inbound[other][t].add(c)

    # What a crate names of each dependency in non-test code: the weight of the edge.
    imports = defaultdict(lambda: defaultdict(set))
    for c in crates:
        for rel, code in src[c].items():
            if Path(rel).parts[0] != "src" or is_test_file(c, Path(rel)):
                continue
            prod = re.split(r"#\[cfg\(test\)\]", code, maxsplit=1)[0]
            for d in crates[c]["deps"]:
                for p in first_paths(prod, lib_ident[d]):
                    imports[c][d].add("::".join(p))

    lim = {}
    if LIMITS.exists():
        cur = None
        for line in LIMITS.read_text().splitlines():
            m = re.match(r"\[(.+)\]", line.strip())
            if m:
                cur = m.group(1)
                lim[cur] = {}
            elif cur and "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                lim[cur][k.strip()] = v.strip()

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
        return s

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
    w("*tests* every line under `tests/`. Risk counts are in non-test code (before the first `#[cfg(test)]` of a file).")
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
        for c in sorted(crates) for x in crates[c]["deps"] if x != "om-ir" and len(imports[c][x]) <= 2) + ".")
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
            inn = sorted(inbound[c].get(u, set()) | inbound[c].get(u.split("::")[0] + "::*", set()))
            w(f"| `{u}` | {units[c][u]} | {', '.join(outs) or '—'} | {', '.join(inn) or '—'} |")
        root_in = sorted(inbound[c].get("(root)", set()))
        if root_in:
            w(f"| *(crate root, unresolved)* | | | {', '.join(root_in)} |")
        w("")
        cands = []
        tops = sorted({u.split("::")[0] for u in units[c] if u != "bin"})
        for top in tops:
            members = [u for u in units[c] if u == top or u.startswith(top + "::")]
            lines = sum(units[c][u] for u in members)
            if lines < 800:
                continue
            outside = set()
            for u in members:
                outside |= {v for v in named_by_unit[u] if v not in members and not v.startswith("(")}
            ext = set()
            for u in members:
                ext |= inbound[c].get(u, set())
            ext |= inbound[c].get(top + "::*", set())
            if not outside and len(ext) <= 1:
                cands.append((lines, top + ("/" if len(members) > 1 else ""), sorted(ext)))
            if len(members) > 1:
                for u in members:
                    if u == top or units[c][u] < 800 or u in test_units[c]:
                        continue
                    o = {v for v in named_by_unit[u] if v != u and not v.startswith("(")}
                    e = inbound[c].get(u, set())
                    if not o and len(e) <= 1:
                        cands.append((units[c][u], u, sorted(e)))
        if cands:
            w("Split candidates (800+ lines; no other unit of this crate names it; at most one other crate does. "
              "`x/` is a whole folder): " +
              "; ".join(f"`{u}` {n} lines" + (f" (used by {', '.join(e)})" if e else " (no outside user)")
                        for n, u, e in sorted(cands, reverse=True)))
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
                          "named_by_crates": sorted(inbound[c].get(u, set()) | inbound[c].get(u.split("::")[0] + "::*", set()))}
                      for u in units[c]},
            "candidates": [{"unit": u, "lines": n, "used_by": e} for n, u, e in sorted(cands, reverse=True)],
        }
    if "--json" in sys.argv[1:]:
        print(json.dumps(crate_json, indent=1, sort_keys=True))
        return
    text = "\n".join(L) + "\n"
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
