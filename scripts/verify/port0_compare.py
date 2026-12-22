"""PORT-0: compare a CPU run of PR-MLX-3's `mlx2` mode with the M1's committed run (ONE_MIND.md §8.4.24).

Provenance: written in this repository (2026-12-22, packet PORT-0). No source counterpart.

Not a gate of PR-MLX-3: that judge's bounds were calibrated on the M1's Metal arithmetic and do not carry to
another backend. This reads the 32 ids each run fed back (`fed32` lines) and, where the CPU run first differs
from the M1, the CPU logits at that row: the gap between the CPU's pick and the M1's pick, and the M1 pick's
rank among the CPU logits (0 = tied for first).

Usage (python -I -B): port0_compare.py <M1 ours.txt> <CPU ours.txt> [<CPU f32 dir>]
The f32 directory holds the CPU run's <label>-<case>.OURS.f32 files (33 rows of vocab float32); without it only
the ids are compared. Exit status 0 always: this is a record, not a verdict.
"""
import array
import os
import sys


def read(path):
    head, fed, cur = {}, {}, None
    with open(path) as f:
        for line in f:
            w = line.split()
            if not w:
                continue
            if w[0] == "case":
                cur = w[1]
            elif w[0] == "fed32" and cur is not None:
                fed[cur] = [int(x) for x in w[1:]]
            elif cur is None and len(w) == 2:
                head[w[0]] = w[1]
    return head, fed


def row(path, vocab, i):
    a = array.array("f")
    with open(path, "rb") as f:
        f.seek(4 * vocab * i)
        a.frombytes(f.read(4 * vocab))
    if sys.byteorder != "little":
        a.byteswap()
    return a


def main(argv):
    if len(argv) not in (3, 4):
        sys.exit(__doc__)
    mh, m = read(argv[1])
    ch, c = read(argv[2])
    for key in ("weights_digest", "cases_sha256", "vocab", "checkpoint_label"):
        if mh.get(key) != ch.get(key):
            sys.exit("port0_compare: the runs differ in %s (m1=%s, cpu=%s)" % (key, mh.get(key), ch.get(key)))
    vocab = int(ch["vocab"])
    label = ch["checkpoint_label"]
    print("checkpoint %s, m1 arch %s, cpu arch %s" % (label, mh.get("arch"), ch.get("arch")))
    same = 0
    for case in c:
        a, b = m[case], c[case]
        i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if i is None:
            same += 1
            print("  %-9s all %d ids equal" % (case, len(b)))
            continue
        text = "  %-9s first differs at id %d (cpu %d, m1 %d)" % (case, i, b[i], a[i])
        if len(argv) == 4:
            r = row(os.path.join(argv[3], "%s-%s.OURS.f32" % (label, case)), vocab, i)
            rank = sum(1 for v in r if v > r[a[i]])
            text += ": cpu logit of its pick minus the m1 pick %.4f, m1 pick's rank %d" % (r[b[i]] - r[a[i]], rank)
        print(text)
    print("%d of %d cases equal in all ids" % (same, len(c)))


if __name__ == "__main__":
    main(sys.argv)
