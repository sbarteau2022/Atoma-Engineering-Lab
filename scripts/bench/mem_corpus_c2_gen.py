#!/usr/bin/env python3
"""Provenance: written in this repository for PR-MEM-2C (ONE_MIND.md, packet DAG-4), 2026-12-21.

Writes the session scripts of corpus c2: SESSIONS sessions, each four questions about one
focus file of the lab repository at the pinned commit. The focus files are drawn, not
chosen: SESSIONS distinct files, uniformly without replacement (the first SESSIONS places of
a Fisher-Yates shuffle) from the pool (every crates/*/src/**.rs file of at
least MIN_LINES lines at the pin, in path order) by SplitMix64 seeded with the first eight
bytes, little-endian, of SHA-256("corpus-c2" + the commit that froze PR-MEM-2C, as the
64 hex characters preregistrations.freeze records). So no session exists before the freeze.

Usage: mem_corpus_c2_gen.py REPO FREEZE_COMMIT_HEX OUT_DIR
Writes OUT_DIR/sessions.txt, OUT_DIR/split.txt and OUT_DIR/sessions/sNNN/{task.txt,turns.txt}.
"""
import hashlib
import os
import subprocess
import sys

PIN = "661ec0e5256f9608c8232c2abe4bac063cc8f9f7235c34ec6a0bbfee1f87ac96"
SESSIONS = 96
MIN_LINES = 200
MASK = (1 << 64) - 1
# Mix(20261221).below(176) four times, pinned in om-reuse (mem2c.rs tests) as well.
PINNED = [157, 4, 94, 136]
PREFACE = (
    "The repository to work on is the workspace: read it with file_read, symbol_read and "
    "seam_walk, using paths relative to its root (for example crates/om-dag/src/lib.rs). "
    "The shell is not available. After you answer each question, call yield_turn alone with "
    "your answer as the reply; the next question follows. Call finish only after the last "
    "question."
)
TURNS = [
    "Read {f} and explain what it does. Cite the functions you read.",
    "Pick the function or type in {f} that the rest of the repository depends on most, walk "
    "its seams, and explain one place outside {f} that uses it. Read that code before you answer.",
    "Which other file of the repository does {f} depend on most? Read it and explain what "
    "{f} takes from it.",
    "Go back over what you read and list the invariants {f} relies on, each with the function "
    "that enforces it. Check the code again where you are unsure.",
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


def pool(repo):
    names = subprocess.run(
        ["git", "-C", repo, "ls-tree", "-r", "--name-only", PIN],
        check=True, capture_output=True, text=True,
    ).stdout.split("\n")
    out = []
    for n in sorted(names):
        parts = n.split("/")
        if len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src" and n.endswith(".rs"):
            body = subprocess.run(
                ["git", "-C", repo, "show", f"{PIN}:{n}"], check=True, capture_output=True
            ).stdout
            if body.count(b"\n") >= MIN_LINES:
                out.append(n)
    return out


def main():
    repo, freeze, out = sys.argv[1:4]
    if len(freeze) != 64 or any(c not in "0123456789abcdef" for c in freeze):
        sys.exit("FREEZE_COMMIT_HEX must be 64 lower-case hex characters")
    files = pool(repo)
    seed = int.from_bytes(hashlib.sha256(b"corpus-c2" + freeze.encode()).digest()[:8], "little")
    check = Mix(20261221)
    if [check.below(176) for _ in range(4)] != PINNED:
        sys.exit("Mix does not match om-reuse's stats::Mix (pinned draws differ)")
    mix = Mix(seed)
    if len(files) < SESSIONS:
        sys.exit(f"pool {len(files)} is under {SESSIONS} sessions")
    order = list(range(len(files)))
    for k in range(SESSIONS):
        j = k + mix.below(len(order) - k)
        order[k], order[j] = order[j], order[k]
    listing = [f"# corpus c2: pool {len(files)} files, seed {seed}, freeze {freeze}\n"]
    split = ["# corpus c2 has no dev sessions: nothing is fitted on it (PR-MEM-2C); c1 was the dev corpus\n"]
    for k in range(1, SESSIONS + 1):
        name = f"s{k:03d}"
        focus = files[order[k - 1]]
        turns = [t.format(f=focus) for t in TURNS]
        d = os.path.join(out, "sessions", name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "task.txt"), "w") as fh:
            fh.write(PREFACE + "\n\n" + turns[0] + "\n")
        body = "om-loop turns v1\n"
        for n, t in enumerate(turns[1:], start=2):
            body += f"turn {n} {len(t.encode()) + 1}\n{t}\n\n"
        with open(os.path.join(d, "turns.txt"), "w") as fh:
            fh.write(body)
        text = "\n---\n".join(turns) + "\n"
        listing.append(f"## {name}\n{text}")
        split.append(f"{name} held {hashlib.sha256(text.encode()).hexdigest()} turns={len(turns)}\n")
    with open(os.path.join(out, "sessions.txt"), "w") as fh:
        fh.write("".join(listing))
    with open(os.path.join(out, "split.txt"), "w") as fh:
        fh.write("".join(split))
    print(f"pool {len(files)} seed {seed} sessions {SESSIONS}")


if __name__ == "__main__":
    main()
