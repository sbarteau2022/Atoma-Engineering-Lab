#!/usr/bin/env python3
"""Generate the README's edge table from evidence/system/edges.toml (packet SYS, task SYS-8).

  edge_table.py           print the table
  edge_table.py --write   write it between the edge-table markers inside README.md's status block
  edge_table.py --check   exit 1, naming the cause, when the README's table is not the generated one or a
                          receipt names a test function its file does not hold
  --root DIR              another tree (the tests use a scratch copy)

Provenance: written in this repository (2026-12-24, packet SYS, ONE_MIND.md §8.4.50). The consumer is
scripts/docs/check_readme.py, which runs --check.
"""
import pathlib, re, sys, tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
BEGIN, END = "<!-- edge-table:begin -->", "<!-- edge-table:end -->"


def problems_and_table():
    edges = tomllib.loads((ROOT / "evidence/system/edges.toml").read_text())["edge"]
    bad, rows = [], []
    for want, e in enumerate(edges, 1):
        if e["n"] != want:
            bad.append(f"edges.toml: edge {e['n']} is in place {want}")
        cites = []
        for r in e["receipts"]:
            path, _, func = r.partition("::")
            f = ROOT / path
            if not f.is_file():
                bad.append(f"edges.toml edge {e['n']}: receipt file missing: {path}")
            elif not re.search(rf"^\s*(?:async )?fn {re.escape(func)}\(", f.read_text(), re.M):
                bad.append(f"edges.toml edge {e['n']}: {path} has no test function {func}")
            cites.append(f"[{pathlib.Path(path).name}]({path})")
        rows.append(f"| {e['n']} | {e['connects']} | {e['closed_by']} | {e['state']} | {', '.join(cites) or 'none yet'} |")
    table = "\n".join([
        "The five edges between the engine and the harness, and what closes each (generated from "
        "[edges.toml](evidence/system/edges.toml) by `scripts/docs/edge_table.py`).",
        "",
        "| Edge | Connects | Closed by | State | Receipts |",
        "|---|---|---|---|---|",
        *rows,
    ])
    return bad, table


def main(argv):
    global ROOT
    if "--root" in argv:
        ROOT = pathlib.Path(argv[argv.index("--root") + 1]).resolve()
    bad, table = problems_and_table()
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text()
    if "--write" in argv:
        if bad:
            print("\n".join(bad))
            return 1
        if readme.count(BEGIN) != 1 or readme.count(END) != 1:
            print(f"README.md needs one {BEGIN} and one {END} inside the status block")
            return 1
        a, b = readme.index(BEGIN) + len(BEGIN), readme.index(END)
        readme_path.write_text(readme[:a] + "\n" + table + "\n" + readme[b:])
        return 0
    if "--check" in argv:
        if readme.count(BEGIN) != 1 or readme.count(END) != 1:
            bad.append(f"README.md has no single {BEGIN} ... {END} pair")
        else:
            a, b = readme.index(BEGIN) + len(BEGIN), readme.index(END)
            if readme[a:b].strip("\n") != table:
                bad.append("README edge table is stale: run scripts/docs/edge_table.py --write")
        print("\n".join(bad) if bad else "edge table OK")
        return 1 if bad else 0
    print(table)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
