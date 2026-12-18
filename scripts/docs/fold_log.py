#!/usr/bin/env python3
"""Fold pending design-adjustment rows from adjustment-log/ into ONE_MIND.md §11.

Usage: fold_log.py                 fold every adjustment-log/*.row into §11 and delete the files
       fold_log.py --check         exit 1 if a pending row file is malformed
       fold_log.py --check-pr BASE also exit 1 if this tree has more §11 table rows than
                                   ONE_MIND.md at the git revision BASE (a pull request must
                                   add its row as a file, not as a line in §11)

Why: every pull request used to append its §11 row at the same place, the end of
the table, so any two open pull requests conflicted there, and each merge re-broke
the rest (owner, 2026-12-18: "why do these take so long to clear"). A new file per
row never conflicts. GitHub's merge button ignores `merge=union` in .gitattributes,
so the fix has to be structural; this is the news-fragment pattern of towncrier,
changesets and reno. The rows are folded on main by `.github/workflows/fold-log.yml`
right after the merge, and in the gate before the document checks run, so ONE_MIND.md
stays the one document (§3.3) and a row is only a file between merge and fold.

A row file holds exactly one line: a §11 table row, `| YYYY-MM-DD | what | why |`.
Rows fold in file-name order, so name files `<date>-<topic>.row`.
Provenance: written by the engine thread, 2026-12-18 (coordinator relay of the audit
thread's recommendation after the owner's question).
"""
import pathlib, re, subprocess, sys

root = pathlib.Path(__file__).resolve().parents[2]
doc = root / "ONE_MIND.md"
pending = root / "adjustment-log"
HEAD, NEXT = "## 11. Design adjustment log", "\n## 12. "
ROW = re.compile(r"^\| \d{4}-\d{2}-\d{2} \| .+ \| .+ \|$")


def fail(msg):
    print(f"fold_log: {msg}", file=sys.stderr)
    sys.exit(1)


def section(text):
    if text.count(HEAD) != 1:
        fail(f"ONE_MIND.md must hold exactly one '{HEAD}' heading")
    start = text.index(HEAD)
    end = text.find(NEXT, start)
    if end < 0:
        fail("ONE_MIND.md §11 has no following '## 12.' heading")
    return start, end


def rows(text):
    s, e = section(text)
    return [l for l in text[s:e].split("\n") if l.startswith("| 2")]


def row_files():
    if not pending.exists():
        return []
    if not pending.is_dir():
        fail(f"{pending.relative_to(root)} must be a directory")
    out = []
    for p in sorted(pending.iterdir()):
        if p.suffix != ".row" or not p.is_file():
            fail(f"{p.relative_to(root)}: only <date>-<topic>.row files belong here")
        lines = [l for l in p.read_text().split("\n") if l.strip()]
        if len(lines) != 1 or not ROW.match(lines[0]):
            fail(f"{p.relative_to(root)}: must hold exactly one line '| YYYY-MM-DD | what | why |'")
        if not p.name.startswith(lines[0][2:12]):
            fail(f"{p.relative_to(root)}: name must start with the row's date {lines[0][2:12]}")
        out.append((p, lines[0]))
    return out


text = doc.read_text()
files = row_files()
args = sys.argv[1:]
if args[:1] == ["--check"]:
    sys.exit(0)
if args[:1] == ["--check-pr"]:
    if len(args) != 2:
        fail("--check-pr needs the base revision")
    try:
        base = subprocess.run(["git", "show", f"{args[1]}:ONE_MIND.md"], cwd=root, check=True,
                              capture_output=True, text=True).stdout
    except subprocess.CalledProcessError as e:
        fail(f"cannot read ONE_MIND.md at {args[1]}: {e.stderr.strip()}")
    added = len(rows(text)) - len(rows(base))
    if added > 0:
        fail(f"this change adds {added} row(s) directly to ONE_MIND.md §11. Put each in its own "
             "file adjustment-log/<date>-<topic>.row instead (one line, the same table row); "
             "it is folded into §11 on main after the merge, and two pull requests then never "
             "conflict on the log.")
    sys.exit(0)
if args:
    fail(f"unknown arguments {args}")
if not files:
    print("fold_log: no pending rows")
    sys.exit(0)
s, e = section(text)
body = text[s:e].split("\n")
last = max((i for i, l in enumerate(body) if l.startswith("| ")), default=None)
if last is None:
    fail("ONE_MIND.md §11 has no table")
body[last + 1:last + 1] = [line for _, line in files]
doc.write_text(text[:s] + "\n".join(body) + text[e:])
for p, _ in files:
    p.unlink()
if not any(pending.iterdir()):
    pending.rmdir()
print(f"fold_log: folded {len(files)} row(s) into §11")
