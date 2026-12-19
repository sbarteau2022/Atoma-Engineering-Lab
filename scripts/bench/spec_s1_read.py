# Provenance: written in this repository for packet SPEC-S1 (PR-SPEC-S1), 2026-12-19.
# Consumers: scripts/bench/spec_s1.sh, scripts/bench/tests/test_spec_s1_read.sh.
"""The reader of PR-SPEC-S1 (ONE_MIND.md §6). Every figure is derived here from the records
`parity verify-time` wrote; nothing the runner prints is a verdict.

    python3 -I scripts/bench/spec_s1_read.py <record> [<record> ...]     one record per checkpoint

A `dry` record carries no times: its cells are counted and nothing else is printed.
Exit 0: every record is whole (and, for a run, the table and the four lines are printed).
Exit 1: a record is malformed, or a cell is missing, repeated or unexpected.
"""
import statistics
import sys

CONTEXTS = (128, 512, 1024)
WIDTHS = (2, 4, 8, 16)
SOLO_STEPS = 16
VOID_SPREAD = 1.25


def arms(m):
    mid = (m - 1) // 2
    return ["full", "0"] + ([str(mid)] if mid > 0 else [])


def fail(msg):
    print(f"spec_s1_read: {msg}", file=sys.stderr)
    sys.exit(1)


def quartiles(xs):
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[0], statistics.median(xs), q[2]


def read(path):
    try:
        lines = open(path, encoding="ascii").read().split("\n")
    except (OSError, UnicodeDecodeError) as e:
        fail(f"{path}: {e}")
    if lines[-1] != "" or len(lines) < 3:
        fail(f"{path}: not a whole record (no final newline)")
    lines.pop()
    if lines[0] not in ("PR-SPEC-S1 run", "PR-SPEC-S1 dry"):
        fail(f"{path}: first line is not a PR-SPEC-S1 record")
    dry = lines[0].endswith("dry")
    head, solo, passes, end = {}, {}, {}, None
    for n, line in enumerate(lines[1:], 2):
        w = line.split(" ")
        where = f"{path}:{n}"
        if end is not None:
            fail(f"{where}: text after the end line")

        def time(x):
            if dry:
                if x != "-":
                    fail(f"{where}: a dry record holds a time")
                return None
            if not x.isdigit() or int(x) == 0:
                fail(f"{where}: not a time ({x})")
            return int(x)

        if w[0] == "solo" and len(w) == 6:
            key = (w[1], int(w[2]), int(w[3]), int(w[4]))
            if key in solo:
                fail(f"{where}: repeated solo line {key}")
            solo[key] = time(w[5])
        elif w[0] == "pass" and len(w) == 8 and w[6] == "next":
            key = (int(w[1]), int(w[2]), int(w[3]), w[4])
            if key in passes:
                fail(f"{where}: repeated pass line {key}")
            passes[key] = (time(w[5]), time(w[7]))
        elif w[0] == "end" and len(w) == 2:
            end = int(w[1])
        elif w[0] == "kernel_answer" and len(w) == 3:
            head["kernel_answer " + w[1]] = w[2]
        elif len(w) >= 2 and w[0] not in head:
            head[w[0]] = " ".join(w[1:])
        else:
            fail(f"{where}: unexpected line ({line[:60]})")
    for k in ("checkpoint_label", "weights_digest", "commit", "rounds", "kernel_answer verify", "kernel_answer off"):
        if k not in head:
            fail(f"{path}: no {k} line")
    if end is None or end != len(passes):
        fail(f"{path}: the end line counts {end}, the record holds {len(passes)} passes")
    if head["kernel_answer verify"] != head["kernel_answer off"]:
        fail(f"{path}: the two engines answered with different kernels")
    rounds = int(head["rounds"])
    if dry != (rounds == 0):
        fail(f"{path}: rounds {rounds} does not fit a {'dry' if dry else 'timed'} record")
    want_pass = {(p, r, m, a) for p in CONTEXTS for r in range(rounds + 1) for m in WIDTHS for a in arms(m)}
    want_solo = {(e, p, r, i) for e in ("verify", "off") for p in CONTEXTS for r in range(rounds + 1) for i in range(SOLO_STEPS)}
    for name, got, want in (("pass", set(passes), want_pass), ("solo", set(solo), want_solo)):
        if got != want:
            miss, extra = sorted(want - got), sorted(got - want)
            fail(f"{path}: {name} cells: {len(miss)} missing (first {miss[:1]}), {len(extra)} unexpected (first {extra[:1]})")
    return head, solo, passes, rounds, dry


def judge(label, solo, passes, rounds):
    """Prints one checkpoint's table; returns {line: [(holds, void), ...]} per cell."""
    out = {"H1": [], "K1": [], "H2": [], "H3": [], "H4": []}
    timed = range(1, rounds + 1)
    print(f"checkpoint {label}: {rounds} rounds after the warm-up; times in ms (p25 median p75)")
    for p in CONTEXTS:
        base = {}
        for e in ("verify", "off"):
            xs = [solo[(e, p, r, i)] for r in timed for i in range(1, SOLO_STEPS)]
            first = statistics.median([solo[(e, p, r, 0)] for r in timed])
            lo, med, hi = quartiles(xs)
            base[e] = (med, hi / lo > VOID_SPREAD)
            print(f"  P={p:<5} solo {e:<6} {lo / 1e6:8.3f} {med / 1e6:8.3f} {hi / 1e6:8.3f}"
                  f"   first step after the start {first / 1e6:8.3f}{'   VOID' if base[e][1] else ''}")
        t, t_void = base["verify"]
        ratio = t / base["off"][0]
        out["H4"].append((0.97 <= ratio <= 1.03, t_void or base["off"][1]))
        print(f"  P={p:<5} solo verify / solo off = {ratio:.3f}")
        for m in WIDTHS:
            cell, void = {}, t_void
            for a in arms(m):
                lo, med, hi = quartiles([passes[(p, r, m, a)][0] for r in timed])
                nlo, nmed, nhi = quartiles([passes[(p, r, m, a)][1] for r in timed])
                v = hi / lo > VOID_SPREAD or nhi / nlo > VOID_SPREAD
                void = void or v
                cell[a] = (med, nmed)
                # The pass and the step after it, less that step's usual time, in single steps.
                cost = (med + nmed) / t - 1
                print(f"  P={p:<5} M={m:<2} {a:>4}: pass {lo / 1e6:8.3f} {med / 1e6:8.3f} {hi / 1e6:8.3f}"
                      f"   = {med / t:6.2f} steps   next {nmed / t:5.2f}   cost {cost:6.2f}   pays above {max(cost - 1, 0):5.2f} accepted"
                      f"{'   VOID' if v else ''}")
                out["H3"].append((0.95 <= nmed / t <= 1.05, v or t_void))
            r_full = cell["full"][0] / t
            out["K1"].append((r_full >= m, void))
            if m >= 8:
                out["H1"].append((r_full <= 0.75 * m, void))
                back = (cell["0"][0] - cell["full"][0]) / (m - 1) / t
                out["H2"].append((back <= 0.05, void))
                print(f"  P={p:<5} M={m:<2} a rejected draft token adds {100 * back:+.2f} percent of a single step")
    return out


def main():
    if len(sys.argv) < 2:
        fail("usage: spec_s1_read.py <record> [<record> ...]")
    records = [read(p) for p in sys.argv[1:]]
    labels = [r[0]["checkpoint_label"] for r in records]
    if len(set(labels)) != len(labels):
        fail("two records of one checkpoint")
    if any(r[4] for r in records):
        if not all(r[4] for r in records):
            fail("dry and timed records together")
        for head, _, passes, _, _ in records:
            print(f"DRY {head['checkpoint_label']}: {len(passes)} passes gave the single steps' ids; no time was recorded")
        return
    if len({r[3] for r in records}) != 1 or len({r[0]["commit"] for r in records}) != 1:
        fail("the records are not of one sitting (rounds or commit differ)")
    total = {}
    for head, solo, passes, rounds, _ in records:
        for k, v in judge(head["checkpoint_label"], solo, passes, rounds).items():
            total.setdefault(k, []).extend(v)

    def line(name, text, need_all):
        cells = total[name]
        if any(v for _, v in cells):
            return f"{name} NOT JUDGED (a cell it reads is VOID): {text}"
        n = sum(h for h, _ in cells)
        ok = n == len(cells) if need_all else n > 0
        return f"{name} {'HOLDS' if ok else 'MISSED'} ({n} of {len(cells)} cells): {text}"

    print()
    print(line("H1", "a full pass of 8 or 16 rows costs at most 0.75 M single steps", True))
    kill = total["K1"]
    if any(v for _, v in kill):
        print("K1 NOT JUDGED (a cell it reads is VOID)")
    else:
        n = sum(h for h, _ in kill)
        print(f"K1 {'KILL' if n == len(kill) else 'no kill'} ({n} of {len(kill)} cells): a full pass of M rows costs M single steps or more")
    print(line("H2", "a rejected draft token adds at most 5 percent of a single step (M = 8, 16)", True))
    print(line("H3", "the step after a pass is within 5 percent of a single step", True))
    print(line("H4", "single steps under the test arm are within 3 percent of single steps without it", True))


if __name__ == "__main__":
    main()
