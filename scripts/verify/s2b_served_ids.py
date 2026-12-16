# Provenance: ours, written for packet S-2b (review s2-R15, F1), 2026-12-16. Consumers: evidence/m1/s2b/run.sh, scripts/repro/all.sh.
"""Binds an S-2b run to the server: the 32 ids ours fed must be the 32 tokens om-server replied with in R-033.

    python3 -I scripts/verify/s2b_served_ids.py <label>-ours-A.txt evidence/m1/s2/<label>-raw.txt

The parity runner copies om-sched's prefill schedule; it does not call om-sched. Equal ids on every case say the copy
is the schedule that was served. Exit 0 when all 13 agree, 1 when one does not, 2 when a file cannot be read so.
"""
import sys

CASES = ("chat-b02 chat-b04 p1-64 p1-256 p1-1024 one new-a new-b new-c held-a held-b held-c held-d").split()


def refuse(why):
    print("refused: " + why)
    raise SystemExit(2)


def ours(path):
    rows, name, setting, label = {}, None, None, None
    with open(path) as f:
        for line in f:
            key, _, rest = line.rstrip("\n").partition(" ")
            if key == "setting":
                setting = rest
            elif key == "checkpoint_label":
                label = rest
            elif key == "case":
                name = rest
            elif key == "fed32":
                if name is None or name in rows:
                    refuse("%s: ids without a case, or a case twice" % path)
                rows[name] = rest.split()
    if setting != "paged-decode-served":
        refuse("%s is of setting %s, not of the served schedule" % (path, setting))
    return label, rows


def served(path):
    rows = {}
    with open(path) as f:
        for line in f:
            word = line.split()
            if word and word[0] == "r030":
                if word[1] in rows:
                    refuse("%s: %s twice" % (path, word[1]))
                rows[word[1]] = word[2:]
    return rows


def main(a, b):
    label, mine = ours(a)
    theirs = served(b)
    if not b.rsplit("/", 1)[-1].startswith("%s-" % label):
        refuse("%s is not the server's file for %s" % (b, label))
    for rows, path in ((mine, a), (theirs, b)):
        if list(rows) != CASES or any(len(r) != 32 for r in rows.values()):
            refuse("%s does not hold 32 ids for each of the 13 cases in order" % path)
    bad = 0
    for name in CASES:
        if mine[name] != theirs[name]:
            at = next(i for i in range(32) if mine[name][i] != theirs[name][i])
            print("%s %s: differs from the server's reply at token %d" % (label, name, at))
            bad += 1
    print("%s: %d of 13 cases fed the tokens the server replied with" % (label, 13 - bad))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        refuse("usage: s2b_served_ids.py <ours-A.txt> <server raw.txt>")
    raise SystemExit(main(*sys.argv[1:]))
