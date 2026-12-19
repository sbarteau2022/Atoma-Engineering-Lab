#!/usr/bin/env python3
"""Fold pending design-adjustment rows from adjustment-log/ into ONE_MIND.md §11.

Usage: fold_log.py                 fold every adjustment-log/*.row into §11 and delete the files
       fold_log.py --check         exit 1 if a pending row file is malformed
       fold_log.py --check-pr BASE also exit 1 if this tree adds a §11 table line that is not a
                                   pending row folded by hand, or changes §11's last table line,
                                   against ONE_MIND.md at the git revision BASE (a pull request
                                   adds its row as a file, not as a line in §11). On a pull
                                   request's merge ref BASE is HEAD^1, the main the ref was built
                                   on, so the count is exactly what the merge adds.
Any other argument is refused (exit 1).

Why: every pull request used to append its §11 row at the same place, the end of
the table, so any two open pull requests conflicted there, and each merge re-broke
the rest (owner, 2026-12-18: "why do these take so long to clear"). A new file per
row never conflicts. GitHub's merge button ignores `merge=union` in .gitattributes,
so the fix has to be structural; this is the news-fragment pattern of towncrier,
changesets and reno. The rows are folded on main by `.github/workflows/fold-log.yml`
right after the merge, and in the gate before the document checks run, so ONE_MIND.md
stays the one document (§3.3) and a row is only a file between merge and fold.

A row file holds exactly one line: a §11 table row, `| YYYY-MM-DD | what | why |`,
three cells, the first a real calendar date that starts the file's name. A `|`
inside backticks or written `\\|` is text, not a cell edge. Rows fold in file-name
order, so name files `<date>-<topic>.row`. This script, not G-DOC-1, is what keeps
anything but `.row` files out of adjustment-log/ (G-DOC-1 allows the directory).

What --check-pr counts as a §11 table line: every line of §11 that starts with `|`,
with or without a space after it. It refuses:
  - more such lines than at BASE, unless the extra lines are, in order and at the end,
    exactly the rows of BASE's pending files that this tree deletes (a fold done by
    hand in a pull request, when fold-log.yml could not fold on main; it is checked
    like the bot's fold);
  - a change to the last table line at BASE (the line every fold inserts after; a
    pull request that edits or replaces it conflicts with the next fold commit).
An edit to an earlier row is a correction and is allowed; it does not conflict
with a fold.

After a fold, the script checks that the new document is the old one with exactly
the folded lines inserted, in order, after §11's last table line, and nothing else
changed; it refuses to write or delete anything otherwise (review of PR 129, S3-1).

Provenance: written by the engine thread, 2026-12-18 (coordinator relay of the audit
thread's recommendation after the owner's question); the strict row check, the
post-fold check, the HEAD^1 base and the line count above follow the independent
review of PR 129 (evidence/review/one-mind-mergeable-R15.txt, S3-1 to S3-4).
"""
import datetime, pathlib, subprocess, sys

root = pathlib.Path(__file__).resolve().parents[2]
doc = root / "ONE_MIND.md"
pending = root / "adjustment-log"
HEAD, NEXT = "## 11. Design adjustment log", "\n## 12. "
CELLS = 3


def fail(msg):
    print(f"fold_log: {msg}", file=sys.stderr)
    sys.exit(1)


def cells(line):
    """The cells of a table line, split on `|` outside backtick code spans and not
    escaped as `\\|`. A line that starts and ends with `|` gives an empty first and
    last entry around its cells. None when a code span is not closed."""
    out, cur, i, n = [], [], 0, len(line)
    while i < n:
        c = line[i]
        if c == "\\" and i + 1 < n:
            cur.append(line[i:i + 2])
            i += 2
        elif c == "`":
            j = i
            while j < n and line[j] == "`":
                j += 1
            # The span closes at the next run of exactly as many backticks.
            k = j
            while True:
                while k < n and line[k] != "`":
                    k += 1
                if k == n:
                    return None
                m = k
                while m < n and line[m] == "`":
                    m += 1
                if m - k == j - i:
                    break
                k = m
            cur.append(line[i:m])
            i = m
        elif c == "|":
            out.append("".join(cur))
            cur = []
            i += 1
        else:
            cur.append(c)
            i += 1
    out.append("".join(cur))
    return out


def row_problem(line):
    """Why `line` is not a well-formed §11 row, or None."""
    if not (line.startswith("| ") and line.endswith(" |")):
        return "a row starts with '| ' and ends with ' |'"
    parts = cells(line)
    if parts is None:
        return "a backtick code span is not closed"
    inner = parts[1:-1]
    if parts[0] != "" or parts[-1] != "" or len(inner) != CELLS:
        return f"a row has exactly {CELLS} cells (date, what, why); this one has {len(inner)}"
    for k, cell in enumerate(inner):
        if not (cell.startswith(" ") and cell.endswith(" ") and cell.strip()):
            return f"cell {k + 1} is empty or not set off by one space each side"
    date = inner[0].strip()
    try:
        ok = len(date) == 10 and datetime.date.fromisoformat(date).isoformat() == date
    except ValueError:
        ok = False
    if not ok:
        return f"the first cell must be a calendar date YYYY-MM-DD, not {date!r}"
    return None


def section(text, where="ONE_MIND.md"):
    if text.count(HEAD) != 1:
        fail(f"{where} must hold exactly one '{HEAD}' heading")
    start = text.index(HEAD)
    end = text.find(NEXT, start)
    if end < 0:
        fail(f"{where} §11 has no following '## 12.' heading")
    return start, end


def table(text, where="ONE_MIND.md"):
    """Every line of §11 that starts with `|`: the header, the rule and the rows."""
    s, e = section(text, where)
    return [l for l in text[s:e].split("\n") if l.startswith("|")]


def read_row(path, body, at=""):
    """The one row a row file at `path` (relative to the root) holds; `at` names the
    revision it was read at, for the messages."""
    name = path + at
    if not path.endswith(".row"):
        fail(f"{name}: only <date>-<topic>.row files belong in adjustment-log/")
    lines = [l for l in body.split("\n") if l.strip()]
    if len(lines) != 1:
        fail(f"{name}: must hold exactly one line '| YYYY-MM-DD | what | why |', not {len(lines)}")
    why = row_problem(lines[0])
    if why:
        fail(f"{name}: {why}")
    if not pathlib.PurePath(path).name.startswith(lines[0][2:12] + "-"):
        fail(f"{name}: name must start with the row's date {lines[0][2:12]} and a '-'")
    return lines[0]


def row_files():
    if not pending.exists():
        return []
    if not pending.is_dir():
        fail(f"{pending.relative_to(root)} must be a directory")
    out = []
    for p in sorted(pending.iterdir()):
        name = str(p.relative_to(root))
        if p.suffix != ".row" or not p.is_file():
            fail(f"{name}: only <date>-<topic>.row files belong here")
        out.append((p, read_row(name, p.read_text())))
    return out


def reread(files):
    """The rows of `files` read from disk again: the fold's check does not trust the
    list the insertion used."""
    return [read_row(str(p.relative_to(root)), p.read_text()) for p, _ in files]


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                              text=True).stdout
    except subprocess.CalledProcessError as e:
        fail(f"git {' '.join(args)}: {e.stderr.strip()}")


def base_pending(rev):
    """(path, row) of every file under adjustment-log/ at `rev`, in file-name order."""
    out = []
    for path in sorted(git("ls-tree", "-r", "--name-only", rev, "--", "adjustment-log/")
                       .split("\n")):
        if path:
            out.append((path, read_row(path, git("show", f"{rev}:{path}"), f" at {rev}")))
    return out


def check_pr(text, rev):
    git("rev-parse", "--verify", f"{rev}^{{commit}}")
    base = git("show", f"{rev}:ONE_MIND.md")
    old, new = table(base, f"ONE_MIND.md at {rev}"), table(text)
    if not old:
        fail(f"ONE_MIND.md at {rev} has no §11 table")
    by_hand = [row for path, row in base_pending(rev) if not (root / path).exists()]
    added = len(new) - len(old)
    if added > 0:
        if new[:len(old)] == old and new[len(old):] == by_hand:
            print(f"fold_log: {added} §11 row(s) folded by hand from adjustment-log/ files "
                  "this change deletes")
            return
        fail(f"this change adds {added} line(s) directly to ONE_MIND.md §11. Put each row in "
             "its own file adjustment-log/<date>-<topic>.row instead (one line, the same table "
             "row); it is folded into §11 on main after the merge, and two pull requests then "
             "never conflict on the log.")
    if not new or new[-1] != old[-1]:
        fail("this change edits, replaces or removes the last line of the ONE_MIND.md §11 "
             "table, where every fold inserts; the next fold commit would conflict with it. "
             "Leave the last row as it is on main; a new row goes in "
             "adjustment-log/<date>-<topic>.row.")


def folded(text, lines):
    """`text` with `lines` inserted after §11's last table line."""
    s, e = section(text)
    body = text[s:e].split("\n")
    last = max((i for i, l in enumerate(body) if l.startswith("|")), default=None)
    if last is None:
        fail("ONE_MIND.md §11 has no table")
    body[last + 1:last + 1] = lines
    return text[:s] + "\n".join(body) + text[e:]


def check_fold(old, new, rows):
    """The fold's post-condition: `new` is `old` with exactly `rows`, in order, after
    §11's last table line, and no other byte changed."""
    os_, oe = section(old)
    ns, ne = section(new, "the folded ONE_MIND.md")
    if old[:os_] != new[:ns] or old[oe:] != new[ne:]:
        fail("the fold changed ONE_MIND.md outside §11; nothing written, no file deleted")
    ob, nb = old[os_:oe].split("\n"), new[ns:ne].split("\n")
    last = max(i for i, l in enumerate(ob) if l.startswith("|"))
    want = ob[:last + 1] + rows + ob[last + 1:]
    if nb != want:
        grew = len(table(new)) - len(table(old))
        fail(f"the fold did not insert exactly the {len(rows)} pending row(s), in order, after "
             f"the last row of §11 (the table grew by {grew} line(s)); nothing written, no file "
             "deleted")


def fold(text, files):
    new = folded(text, [line for _, line in files])
    check_fold(text, new, reread(files))
    doc.write_text(new)
    if doc.read_text() != new:
        fail("ONE_MIND.md on disk is not the folded text just written; no file deleted")
    for p, _ in files:
        p.unlink()
    if not any(pending.iterdir()):
        pending.rmdir()
    print(f"fold_log: folded {len(files)} row(s) into §11")


def main(args):
    if args not in ([], ["--check"]) and not (len(args) == 2 and args[0] == "--check-pr"):
        fail(f"unknown arguments {args}; usage: fold_log.py [--check | --check-pr BASE]")
    text = doc.read_text()
    files = row_files()
    if args == ["--check"]:
        return
    if args[:1] == ["--check-pr"]:
        check_pr(text, args[1])
        return
    if not files:
        print("fold_log: no pending rows")
        return
    fold(text, files)


if __name__ == "__main__":
    main(sys.argv[1:])
