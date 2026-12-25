#!/usr/bin/env python3
"""Provenance: written in this repository for PR-MEM-2D (ONE_MIND.md, packet DAG-4), 2026-12-21.

Writes the session scripts of corpus c3: work sessions on the lab repository at the pinned
commit, in a writable clone, with the crate's build, tests, clippy and fmt run by the agent.
The owner's rule (2026-12-21): agent sessions are multi-turn work whose output is kept, not
question scripts recorded only to be measured. Each session's diff is collected and checked by
scripts/bench/mem_corpus_c3_session.sh.

The corpus (family `corpus`, the default) is two kinds of task in one shuffled order:

- `dedupe`: one session for every helper function that is duplicated at the pin. A duplicate
  is a free function (its `fn` starts at column 0, with or without `pub`) of at least
  MIN_DUP_LINES lines whose text, less leading and trailing blanks on each line and less a
  leading `pub`, is the same in two or more .rs files of one crate (src and tests alike).
  The task: keep one shared definition and make the other files use it. The session is told
  the function's name, the crate and the number of copies, not the files. Every duplicated
  name of a crate is one session (a name whose copies fall into several different bodies is
  still one session, told how many bodies), less EXCLUDED_DEDUPE (the pilot's). These
  sessions follow from the pin and MIN_DUP_LINES alone: the seed decides only their order.
- `split`: the rest of SESSIONS, each to split one function into smaller named functions.
  The pool is every function outside test code in crates/*/src/**.rs whose body spans
  MIN_LINES ..= MAX_LINES lines (found by `functions`, in path then line order), less
  EXCLUDED_SPLIT (the pilot's); the sessions are the first places of a
  Fisher-Yates shuffle of the pool.

Nothing is chosen by hand. One SplitMix64 stream, seeded with the first eight bytes,
little-endian, of SHA-256(TAG + the commit that froze PR-MEM-2D, as the 64 hex characters
preregistrations.freeze records), shuffles the split pool and then shuffles the sessions of
both kinds into their order. So which functions are split, and every session's place, are
not known before the freeze (the dedupe sessions themselves follow from the pin). Two sessions may work in
the same files, as real work does; each starts from the pin, so each kept diff applies to the
pin on its own.

Usage: mem_corpus_c3_gen.py REPO FREEZE_COMMIT_HEX OUT_DIR [--family split|dedupe] [--tag TAG] [--sessions N]
  (--family/--tag/--sessions are for pilots; the corpus itself is made with none of them.)
       mem_corpus_c3_gen.py --measure split|dedupe NAME FILE...   (after a session: see `measure`)
Writes OUT_DIR/sessions.txt, OUT_DIR/split.txt and OUT_DIR/sessions/sNNN/{task.txt,turns.txt,focus.txt}.
"""
import hashlib
import io
import os
import re
import subprocess
import sys
import tarfile

PIN = "9d1768938deefbb88d00df0332076492084451d4e6ba9162348d4275c0f85cb0"
MIN_LINES = 120
MAX_LINES = 400
MASK = (1 << 64) - 1
PINNED = [157, 4, 94, 136]  # Mix(20261221).below(176) four times, as om-reuse's stats::Mix
MIN_DUP_LINES = 4
SESSIONS = 96  # dedupe sessions are every duplicate; split sessions fill the rest
# The pilot of 2026-12-21 (recorded before the freeze, so not corpus sessions).
EXCLUDED_DEDUPE = [("om-freeze", "repo_root")]
EXCLUDED_SPLIT = [
    ("crates/om-ir/src/regulator.rs", "encode_into"),
    ("crates/om-harness/src/agent/sitrep.rs", "check_reset_call"),
    ("crates/om-core/src/log.rs", "decode_verified"),
    ("crates/om-ir/src/code_graph.rs", "decode"),
    ("crates/om-harness-model/src/wire.rs", "render_request"),
]
SEP = "\n---\n"  # between the turns of a listed session
CLONE = "/c3/repo"
CARGO = "/opt/c3tool/bin/cargo"
PREFACE = (
    "This is a work session on the lab repository at commit {pin}. Your output is kept: the "
    "diff of your working tree is collected at the end and reviewed for merging.\n\n"
    "Reading: read the repository's code with file_read, symbol_read and seam_walk, with paths "
    "relative to the repository root (for example crates/om-dag/src/lib.rs). They read the "
    "repository as it is at that commit, before your edits, and seam_walk finds a symbol's "
    "callers and users. Do your reading of existing code with these tools, not with the "
    "shell: the function, its callers, the types it uses and the tests that cover it.\n\n"
    "Writing, building and testing: a writable clone of the same commit is at {clone}. The "
    "shell is for editing, building, testing and looking at your own changes. It "
    "runs /bin/sh in a scratch directory, so use absolute paths; one call may run "
    "for up to 600 seconds. Edit files in place (for example with a python3 script). cargo is "
    "{cargo} (offline; run it from {clone}). Do not commit and do not change tests to make "
    "them pass.\n\n"
    "The session has four steps. After each step call yield_turn alone with your reply; the "
    "next step follows. Call finish only after the last step."
)
TURNS = [
    "Step 1, understand. The task is to split the function `{fn}` in {f} (it starts at line "
    "{line} and is {n} lines long) into smaller named functions without changing behaviour. "
    "Read the function, the code that calls it and the tests that cover it. Then reply with a "
    "short plan: the pieces you will extract, their names and signatures, and which tests "
    "will tell you the behaviour is unchanged.",
    "Step 2, refactor. Carry out your plan in {clone}/{f}. Keep the signature of `{fn}` and "
    "every public item as it is, add no dependency, and keep the comments that explain why "
    "the code does what it does. Run `cd {clone} && {cargo} check -p {crate} --all-targets` "
    "until it is clean. Reply with what you extracted.",
    "Step 3, verify. Run `cd {clone} && {cargo} test -p {crate}`, then `{cargo} clippy -p "
    "{crate} --all-targets -- -D warnings`, then `{cargo} fmt -p {crate}`. Fix whatever fails "
    "by changing your refactor, not the tests. Reply with the result of each command.",
    "Step 4, review. Read your own diff (`git -C {clone} diff`) against the original "
    "function, and check each caller again. Reply with a summary a reviewer can use: what "
    "moved where, anything you are unsure of, and anything you left undone.",
]


DEDUPE_TURNS = [
    "Step 1, understand. The task is to remove a duplicated helper: {n} files of the crate "
    "{crate} each define the function `{fn}`, {bodies}. Keep one shared definition for each "
    "distinct body and make the other files use it, without changing behaviour. Find every "
    "copy, read how each file uses it, and find where this crate already keeps shared "
    "helpers of that kind. Then reply with a short plan: where the shared definition goes, "
    "what each file imports instead, and which tests will tell you the behaviour is unchanged.",
    "Step 2, refactor. Carry out your plan in {clone}. Add no dependency, keep every public "
    "item of the crate as it is, and keep the comments that explain why the code does what it "
    "does. Run `cd {clone} && {cargo} check -p {crate} --all-targets` until it is clean. Reply "
    "with what you changed in each file.",
    "Step 3, verify. Run `cd {clone} && {cargo} test -p {crate}`, then `{cargo} clippy -p "
    "{crate} --all-targets -- -D warnings`, then `{cargo} fmt -p {crate}`. Fix whatever fails "
    "by changing your refactor, not the tests' assertions. Reply with the result of each command.",
    "Step 4, review. Read your own diff (`git -C {clone} diff`) and check every file that "
    "had a copy. Reply with a summary a reviewer can use: where the shared definition now "
    "lives, what each file does instead, anything you are unsure of, and anything you left undone.",
]


class Mix:
    def __init__(self, seed):
        self.s = seed

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def below(self, n):
        zone = MASK - MASK % n
        while True:
            v = self.next()
            if v < zone:
                return v % n


FN = re.compile(r"\s*(pub(\([a-z]+\))?\s+)?(const\s+)?(async\s+)?(unsafe\s+)?fn\s+([A-Za-z0-9_]+)")


def functions(text):
    """(first line from 1, line count, name) of every fn with a body before the first
    #[cfg(test)] of the file. Braces are counted outside string and char literals and line
    comments; a declaration that ends in `;` before any `{` has no body."""
    cut = text.find("#[cfg(test)]")
    return functions_of((text if cut < 0 else text[:cut]).split("\n"))


def functions_of(lines):
    out = []
    i = 0
    while i < len(lines):
        m = FN.match(lines[i])
        if not m:
            i += 1
            continue
        depth, started, j = 0, False, i
        while j < len(lines):
            s = re.sub(r'"(\\.|[^"\\])*"', '""', lines[j])
            s = re.sub(r"'(\\.|[^'\\])'", "''", s).split("//")[0]
            if not started and ";" in s and "{" not in s:
                break
            depth += s.count("{") - s.count("}")
            if "{" in s:
                started = True
            if started and depth <= 0:
                break
            j += 1
        if started:
            out.append((i + 1, j - i + 1, m.group(6)))
            i = j + 1
        else:
            i += 1
    return out


def free_functions(text):
    """(name, line count, normalised text) of every free function: `fn` at column 0."""
    lines = text.split("\n")
    out = []
    for line, count, name in functions_of(lines):
        head = lines[line - 1]
        if head[:1] in " \t":
            continue
        body = "\n".join(l.strip() for l in lines[line - 1:line - 1 + count])
        out.append((name, count, re.sub(r"^pub(\([a-z]+\))?\s+", "", body)))
    return out


_TREE = {}


def tree(repo):
    """Path to text of every file under crates/ at the pin (one `git archive`)."""
    if not _TREE:
        tar = subprocess.run(
            ["git", "-C", repo, "archive", "--format=tar", PIN, "crates"],
            check=True, capture_output=True,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            for m in t:
                if m.isfile() and (m.name.endswith(".rs") or m.name.endswith("Cargo.toml")):
                    _TREE[m.name] = t.extractfile(m).read().decode("utf-8")
    return _TREE


def show(repo, path):
    return tree(repo)[path]


def pool(repo, excluded):
    names = list(tree(repo))
    out = []
    for n in sorted(names):
        parts = n.split("/")
        if not (len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src" and n.endswith(".rs")):
            continue
        if n.endswith("_tests.rs") or "/tests" in n:
            continue
        for line, count, name in functions(show(repo, n)):
            if MIN_LINES <= count <= MAX_LINES and (n, name) not in excluded:
                out.append((n, line, count, name))
    return out


def duplicates(repo, excluded):
    """(crate dir, name, copies, sorted files, bodies) of every duplicated free function, in
    order: one entry for a name in a crate, whose files are those of every body that two or
    more files share, and whose `bodies` is how many such bodies there are."""
    names = list(tree(repo))
    groups = {}
    for n in sorted(names):
        parts = n.split("/")
        if not (len(parts) >= 3 and parts[0] == "crates" and n.endswith(".rs")):
            continue
        for name, count, body in free_functions(show(repo, n)):
            if count >= MIN_DUP_LINES:
                groups.setdefault((parts[1], name, body), set()).add(n)
    merged = {}
    for (crate, name, _), files in sorted(groups.items()):
        if len(files) >= 2 and (crate, name) not in excluded:
            got = merged.setdefault((crate, name), [set(), 0])
            got[0] |= files
            got[1] += 1
    return [(crate, name, len(files), sorted(files), bodies)
            for (crate, name), (files, bodies) in sorted(merged.items())]


def measure(args):
    """After a session, on working-tree files. `split NAME FILE`: the line count of NAME
    (0 if gone). `dedupe NAME FILE...`: how many of the files still define a free NAME."""
    kind, name, files = args[0], args[1], args[2:]
    if kind == "split":
        got = [c for _, c, n in functions(open(files[0]).read()) if n == name]
        print(f"fn_lines_after {got[0] if got else 0}")
    else:
        left = 0
        for f in files:
            if os.path.exists(f):
                left += sum(1 for n, _, _ in free_functions(open(f).read()) if n == name)
        print(f"definitions_after {left} of {len(files)} files")


def package(repo, crate_dir):
    m = re.search(r'^name\s*=\s*"([^"]+)"', show(repo, f"crates/{crate_dir}/Cargo.toml"), re.M)
    if not m:
        sys.exit(f"crates/{crate_dir}/Cargo.toml names no package")
    return m.group(1)


def write_session(repo, d, kind, item):
    """The task, turns and focus files of one session, in the folder d; its focus and text."""
    if kind == "split":
        f, line, n, name = item
        crate = package(repo, f.split("/")[1])
        fill = dict(f=f, fn=name, line=line, n=n, crate=crate)
        focus = f"split {crate} {name} {f} {line} {n}"
        templates = TURNS
    else:
        crate_dir, name, n, files, bodies = item
        crate = package(repo, crate_dir)
        same = ("all with the same body" if bodies == 1 else
                f"in {bodies} different bodies, each of them copied in two or more files")
        fill = dict(fn=name, n=n, crate=crate, bodies=same)
        focus = f"dedupe {crate} {name} " + " ".join(files)
        templates = DEDUPE_TURNS
    fill.update(clone=CLONE, cargo=CARGO, pin=PIN)
    turns = [t.format(**fill) for t in templates]
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "task.txt"), "w") as fh:
        fh.write(PREFACE.format(**fill) + "\n\n" + turns[0] + "\n")
    body = "om-loop turns v1\n"
    for t_n, t in enumerate(turns[1:], start=2):
        body += f"turn {t_n} {len(t.encode()) + 1}\n{t}\n\n"
    with open(os.path.join(d, "turns.txt"), "w") as fh:
        fh.write(body)
    with open(os.path.join(d, "focus.txt"), "w") as fh:
        fh.write(focus + "\n")
    text = SEP.join(turns) + "\n"
    return focus, text


def main():
    args = sys.argv[1:]
    if args[:1] == ["--measure"]:
        measure(args[1:])
        return
    tag, sessions, family = "corpus-c3", None, "corpus"
    while len(args) > 3:
        if args[3] == "--tag":
            tag = args[4]
        elif args[3] == "--sessions":
            sessions = int(args[4])
        elif args[3] == "--family":
            family = args[4]
        else:
            sys.exit(f"unknown option {args[3]}")
        del args[3:5]
    repo, freeze, out = args
    if len(freeze) != 64 or any(c not in "0123456789abcdef" for c in freeze):
        sys.exit("FREEZE_COMMIT_HEX must be 64 lower-case hex characters")
    check = Mix(20261221)
    if [check.below(176) for _ in range(4)] != PINNED:
        sys.exit("Mix does not match om-reuse's stats::Mix (pinned draws differ)")
    seed = int.from_bytes(hashlib.sha256(tag.encode() + freeze.encode()).digest()[:8], "little")
    mix = Mix(seed)

    def shuffled(items):
        order = list(range(len(items)))
        for k in range(len(order) - 1):
            j = k + mix.below(len(order) - k)
            order[k], order[j] = order[j], order[k]
        return [items[o] for o in order]

    # Pilots draw from the whole pool (they are what the corpus then excludes).
    if family == "split":
        items = pool(repo, [])
        what = f"{len(items)} functions in {len({f[0] for f in items})} files"
        items = [("split", i) for i in shuffled(items)]
    elif family == "dedupe":
        items = duplicates(repo, [])
        what = f"{len(items)} duplicated functions"
        items = [("dedupe", i) for i in shuffled(items)]
    elif family == "corpus":
        splits, dups = pool(repo, EXCLUDED_SPLIT), duplicates(repo, EXCLUDED_DEDUPE)
        take = SESSIONS - len(dups)
        if not 0 < take <= len(splits):
            sys.exit(f"the split pool holds {len(splits)}; {take} are needed")
        what = f"{len(dups)} duplicated functions (all taken) and {len(splits)} long functions ({take} drawn)"
        drawn = shuffled(splits)[:take]
        items = shuffled([("dedupe", i) for i in dups] + [("split", i) for i in drawn])
    else:
        sys.exit(f"unknown family {family}")
    sessions = len(items) if sessions is None else sessions
    if len(items) < sessions:
        sys.exit(f"the pool holds {len(items)}, under {sessions} sessions")
    listing = [f"# {tag}: family {family}, pool {what}, seed {seed}, freeze {freeze}\n"]
    split = [f"# {tag} has no dev sessions: nothing is fitted on it (PR-MEM-2D); c2 was the dev corpus\n"]
    for k, (kind, item) in enumerate(items[:sessions], start=1):
        sname = f"s{k:03d}"
        focus, text = write_session(repo, os.path.join(out, "sessions", sname), kind, item)
        listing.append(f"## {sname} {focus}\n{text}")
        split.append(f"{sname} held {hashlib.sha256(text.encode()).hexdigest()} turns={text.count(SEP) + 1}\n")
    with open(os.path.join(out, "sessions.txt"), "w") as fh:
        fh.write("".join(listing))
    with open(os.path.join(out, "split.txt"), "w") as fh:
        fh.write("".join(split))
    print(f"family {family}, pool {what}, seed {seed}, sessions {sessions}")


if __name__ == "__main__":
    main()
