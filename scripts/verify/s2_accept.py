#!/usr/bin/env python3
"""Re-derives packet S-2's acceptance from the raw file of one run.

Provenance: written in this repository, 2026-12-15 (packet S-2, ONE_MIND.md 8.4.7). Consumers: ledger row
R-033 through scripts/repro/all.sh, and a reader of evidence/m1/s2/.

Usage: s2_accept.py <raw file> <repository root> <8bit|4bit>
Reads no "ok" from the run: it counts the prompts, checks that each is a passage of the committed texts,
compares every reply with the same prompt's reply alone, holds the replies to R-030's prompts to R-030's own
files (a first difference only where the float32 pass decides nothing, and to a token it has in the tie), and
takes the gaps between tokens from the recorded times. Prints the verdict lines; exit 1 if any part fails.
"""
import struct
import sys

REQUESTS, NEW, LONG, CHUNK, STREAMS = 100, 24, 1024, 64, 3


def gaps(times):
    return [(b - a) / 1000 for a, b in zip(times, times[1:])]


def median(v):
    return sorted(v)[len(v) // 2]


def read(path):
    rows = {}
    for line in open(path):
        kind, name, *v = line.split()
        if (kind, name) in rows:
            raise SystemExit("refused: two lines for %s %s" % (kind, name))
        rows[kind, name] = [int(x) for x in v]
    return rows


def r030(root, bits):
    """name -> the 32 greedy tokens of R-030's run A."""
    out, name = {}, None
    for line in open("%s/evidence/m1/mlx3/run/paged-decode/%s-ours-A.txt" % (root, bits)):
        w = line.split()
        if w[:1] == ["case"]:
            name = w[1]
        elif w[:1] == ["fed32"]:
            out[name] = [int(x) for x in w[1:]]
    return out


def reference(root, bits):
    """(name, position) -> (decided, the tokens the float32 pass does not separate there)."""
    out, name = {}, None
    for line in open("%s/evidence/m1/mlx3/run/paged-decode/%s-reference3.txt" % (root, bits)):
        w = line.split()
        if w[:1] == ["case"]:
            name = w[1]
        elif w[:1] == ["pos"] and "decided" in w:
            out[name, int(w[1])] = (w[w.index("decided") + 1] == "yes", w[w.index("candidates") + 1])
    return out


def prompt_sizes(root):
    out, name = {}, None
    for line in open("%s/evidence/m1/mlx3/cases-mlx3.txt" % root):
        w = line.split()
        if w[:1] == ["case"]:
            name = w[1]
        elif w[:1] == ["ids"]:
            out[name] = int(w[1])
    return out


def main(path, root, bits):
    rows, bad = read(path), []
    texts = []
    for n in ("held-c", "held-d"):
        raw = open("%s/evidence/m1/mlx3/held-out/%s.u32" % (root, n), "rb").read()
        texts.append(list(struct.unpack("<%dI" % (len(raw) // 4), raw)))
    names = [str(i) for i in range(REQUESTS)]
    prompts = [rows.get(("prompt", n), []) for n in names]
    if len({tuple(p) for p in prompts}) != REQUESTS or not all(prompts):
        bad.append("there are not %d different prompts" % REQUESTS)
    for n, p in zip(names, prompts):
        if not any(t[i:i + len(p)] == p for t in texts for i in range(len(t))):
            bad.append("prompt %s is not a passage of the committed texts" % n)
    for what in ("first", "second"):
        same = [n for n in names if rows.get((what, n)) == rows.get(("solo", n)) and len(rows.get((what, n), [])) == NEW]
        print("%s concurrent pass: %d of %d replies equal the same prompt alone" % (what, len(same), REQUESTS))
        if len(same) != REQUESTS:
            bad.append("%s pass: replies %s differ" % (what, sorted(set(names) - set(same), key=int)))
    want, ref, sizes = r030(root, bits), reference(root, bits), prompt_sizes(root)
    equal = []
    for name, tokens in want.items():
        got = rows.get(("r030", name), [])
        if len(got) != len(tokens):
            bad.append("R-030 case %s was not asked" % name)
        elif got == tokens:
            equal.append(name)
        else:
            k = next(i for i, (a, b) in enumerate(zip(got, tokens)) if a != b)
            decided, near = ref[name, k]
            print("R-030 case %s: first %d of %d tokens equal; position %d is %s by the float32 pass, whose near-ties"
                  " are %s; ours %d" % (name, k, len(tokens), k, "decided" if decided else "not decided", near, got[k]))
            if sizes[name] <= CHUNK:
                bad.append("R-030 case %s: the prompt fits one prefill step, as R-030 ran it, and the reply differs" % name)
            if decided or str(got[k]) not in near.split(","):
                bad.append("R-030 case %s: another token at a position the float32 pass decides" % name)
    print("R-030 cases with the same 32 greedy tokens: %d of %d" % (len(equal), len(want)))
    first = rows[("long", "first-token-us")][0]
    print("%d-token prompt: first token after %.0f ms" % (LONG, first / 1000))
    for i in range(STREAMS):
        times = [-t for t in rows[("stream-before-us", str(i))]]
        before = gaps(times)
        times += rows[("stream-after-us", str(i))]
        if times != sorted(times):
            bad.append("stream %d: its times are not in order" % i)
        during = [g for g, t in zip(gaps(times), times[1:]) if 0 <= t < first]
        print("stream %d: gap before: median %.1f ms, longest %.1f ms; during the prefill: %d tokens, median %.1f ms,"
              " longest %.1f ms" % (i, median(before), max(before), len(during), median(during), max(during)))
        # The prompt is 16 chunks, one a step, and a stream that never stalls is in each of those steps.
        if len(during) < LONG // CHUNK - 1:
            bad.append("stream %d had %d tokens during the prefill" % (i, len(during)))
    for b in bad:
        print("FAIL " + b)
    print("verdict: " + ("FAIL" if bad else "PASS"))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("8bit", "4bit"):
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
