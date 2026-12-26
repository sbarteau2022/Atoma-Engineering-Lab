#!/usr/bin/env python3
"""The falling, bounded, equal leak, checked by exact fractions (ONE_MIND 3.7.18).

The rule is Fixed Share with a rate that changes (Adamskiy, Koolen, Chernov, Vovk,
JMLR 17(23), 2016). N candidates hold weights p. A step of evidence multiplies each
weight by what that candidate gave to the token that came, and then every candidate
gives away the same share a, split evenly among the others:

    p_i  ->  a/(N-1) + (1 - a*N/(N-1)) * p_i          0 <= a <= (N-1)/N

No number here is measured on a model and none is random: the evidence is every
pattern of a small fixed set. The script proves nothing beyond the cases it walks; the
general statements are the one-line proofs in the document.

Provenance: written for ONE_MIND.md section 3.7.18 (audit of holding, 2026-12-26). The rule and
the bound are the JMLR paper's; no code was taken from it.
Usage: holding_law.py
"""

from fractions import Fraction as F
from itertools import product


def share(p, a):
    n = len(p)
    return [a / (n - 1) + (1 - a * F(n, n - 1)) * x for x in p]


def see(p, like):
    q = [x * l for x, l in zip(p, like)]
    s = sum(q)
    return [x / s for x in q], s


def falling(t, n):
    """The published rate 1/t, held under the largest rate that still orders weights."""
    return min(F(1, t), F(n - 1, n))


def check(name, ok, note=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + note if note else ''}")
    return ok


def main():
    ok = True
    levels = [F(1, 10), F(1, 2), F(9, 10)]

    # 1. The largest rate gives every candidate the same weight, whatever it held.
    good = True
    for n in (2, 3, 4, 8):
        for seed in product(range(1, 4), repeat=min(n, 4)):
            w = [F(seed[i % len(seed)]) for i in range(n)]
            p = [x / sum(w) for x in w]
            good &= share(p, F(n - 1, n)) == [F(1, n)] * n
    ok &= check("1 largest rate = equal pressure on every candidate", good)

    # 2. A bounded rate bounds the weights: no candidate above 1-a, none below a/(N-1).
    good = True
    for n in (2, 3, 5):
        for a in (F(1, 512), F(1, 10), F(1, 3)):
            for lead in (F(1), F(999, 1000), F(1, n)):
                p = [lead] + [(1 - lead) / (n - 1)] * (n - 1)
                q = share(p, a)
                good &= max(q) <= max(1 - a, F(1, n)) and min(q) >= min(a / (n - 1), F(1, n))
                good &= sum(q) == 1
    ok &= check("2 bounded rate = bounded trust, and no candidate is ever lost", good)

    # 3. With two candidates it is the accumulator of Glaze, Kable and Gold (eLife 2015),
    #    their equation 2 with hazard H = a, written without logarithms.
    good = True
    for a in (F(1, 512), F(1, 10), F(2, 5), F(1, 2)):
        r = (1 - a) / a
        for odds in (F(1, 50), F(1, 3), F(1), F(3), F(50)):
            q = share([odds / (1 + odds), 1 / (1 + odds)], a)
            good &= q[0] / q[1] == odds * (r + 1 / odds) / (r + odds)
    ok &= check("3 two candidates = the published evidence accumulator, exactly", good)

    # 4. The same share takes more from a strong belief than from a weak one.
    a = F(1, 10)
    kept = []
    for odds in (F(11, 10), F(2), F(10), F(100), F(10000)):
        q = share([odds / (1 + odds), 1 / (1 + odds)], a)
        kept.append((q[0] / q[1] - 1) / (odds - 1))
    ok &= check(
        "4 at one rate, a stronger belief loses more",
        all(x > y for x, y in zip(kept, kept[1:])),
        "share of the lead kept: " + " ".join(f"{float(x):.4f}" for x in kept),
    )

    # 5. The falling rate 1/t: the lead a candidate may hold grows by one each step.
    n = 2
    caps = []
    p = [F(1), F(0)]
    for t in range(2, 12):
        q = share(p, falling(t, n))
        caps.append(q[0] / q[1])
    ok &= check(
        "5 rate 1/t: the largest lead allowed after t steps is t-1 to 1",
        caps == [F(t - 1) for t in range(2, 12)],
        "leads: " + " ".join(str(c) for c in caps),
    )

    # 6. Published worst case (Theorem 4), on every pattern of five steps, two candidates:
    #    the mix never pays more than the best candidate from the start times 1/prod(1-a_t)
    #    times N. In code lengths this is ln N + ln t (their Corollary 6 for the start).
    good, worst = True, F(1)
    steps = 5
    for like in product(product(levels, repeat=2), repeat=steps):
        p = [F(1, 2)] * 2
        mix, solo = F(1), [F(1)] * 2
        for t, l in enumerate(like, start=1):
            p, s = see(p, l)
            mix *= s
            solo = [x * y for x, y in zip(solo, l)]
            p = share(p, falling(t + 1, 2))
        ratio = max(solo) / mix
        worst = max(worst, ratio)
        good &= ratio <= 2 * steps
    ok &= check(
        "6 cost of holding, against the best candidate of the whole hold, is under N*t",
        good,
        f"worst of {len(levels) ** (2 * steps)} patterns: {float(worst):.4f}, bound {2 * steps}",
    )

    # 7. Where it breaks. One change after h quiet steps. Count the steps until the new
    #    candidate leads, for the falling rate, a fixed rate, and the falling rate with a floor.
    print("7 steps to follow a change that comes after h quiet steps (evidence 9 to 1 a step)")
    print("       h   falling 1/t   floor 1/64   fixed 1/10   restart at the change")
    rows = []
    for h in (4, 16, 64, 256, 1024):
        out = []
        for rate in (
            lambda t: falling(t, 2),
            lambda t: max(falling(t, 2), F(1, 64)),
            lambda t: F(1, 10),
        ):
            p = [0.5, 0.5]
            for t in range(1, h + 1):
                a = float(rate(t + 1))
                w = [p[0] * 0.9, p[1] * 0.1]
                p = [a + (1 - 2 * a) * x / sum(w) for x in w]
            k = 0
            while p[1] <= p[0]:
                k += 1
                a = float(rate(h + k + 1))
                w = [p[0] * 0.1, p[1] * 0.9]
                p = [a + (1 - 2 * a) * x / sum(w) for x in w]
            out.append(k)
        rows.append(out)
        print(f"    {h:5d}   {out[0]:11d}   {out[1]:10d}   {out[2]:10d}   {1:21d}")
    ok &= check(
        "7 without a floor or a restart the falling rate follows late changes more slowly",
        rows[-1][0] > rows[0][0] and rows[-1][1] <= rows[-1][0] and rows[-1][2] == rows[0][2],
    )
    # 8. The rule that passed trial BALANCE-1 already has the falling shape. Its held evidence
    #    is M <- (1-r)M + 1 and its estimate is H/M, so a new outcome moves the estimate by
    #    1/M: everything at the first outcome, then 1/2, 1/3, ... down to the floor r.
    good, shown = True, []
    for r in (F(1, 8), F(1, 32), F(1, 512)):
        m, h, est = F(0), F(0), F(0)
        gains = []
        for t in range(1, 41):
            y = F((t * 7) % 5, 4)
            m = (1 - r) * m + 1
            h = (1 - r) * h + y
            gain = 1 / m
            new = h / m
            good &= t == 1 or new == est + gain * (y - est)
            good &= gain == r / (1 - (1 - r) ** t)
            good &= max(F(1, t), r) <= gain <= F(1, t) + r
            est = new
            gains.append(gain)
        good &= gains[0] == 1 and all(x > y for x, y in zip(gains, gains[1:])) and gains[-1] > r
        shown.append("1/%d: " % r.denominator + " ".join(f"{float(g):.3f}" for g in (gains[0], gains[1], gains[7], gains[39])))
    ok &= check(
        "8 the passed rule learns with a rate that starts at 1 and falls to its leak",
        good,
        "at outcomes 1, 2, 8, 40, leak " + "; ".join(shown),
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
