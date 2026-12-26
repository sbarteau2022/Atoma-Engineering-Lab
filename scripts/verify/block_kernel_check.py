#!/usr/bin/env python3
"""Numeric checks for the derivations in ONE_MIND.md section 3.7.11 (B1 to B7).

Provenance: written in this repository (packet BLOCK-1, 2026-12-23). It is
independent of crates/om-torus: the per-pair coefficients, the feature map and
the block product are written out again here from the formulas of section
3.7.1 K1 and K2 and section 3.7.11 B1.

Standard library only, no random numbers except one fixed seed, f64 throughout.
Each check prints its measured value beside the value the proof predicts and
ends PASS or FAIL. Exit status is 1 if any check fails.

Usage: python3 -I -B scripts/verify/block_kernel_check.py
"""
import random
import sys
from math import acos, comb, cos, exp, pi, sin, sqrt

FAILS = []


def report(ok, text):
    print(("[PASS] " if ok else "[FAIL] ") + text)
    if not ok:
        FAILS.append(text)


def coeffs(n):
    """c_0 .. c_n of K1."""
    scale = float(2 ** n)
    return [comb(2 * n, n) / scale] + [2.0 * comb(2 * n, n - m) / scale for m in range(1, n + 1)]


def phi(n, theta):
    """K2 feature map of one pair, length 2n + 1."""
    c = coeffs(n)
    out = [sqrt(c[0])]
    for m in range(1, n + 1):
        s = sqrt(c[m])
        out.append(s * cos(m * theta))
        out.append(s * sin(m * theta))
    return out


def tensor(n, thetas):
    """B1 feature map of one block: the tensor product over its pairs, first pair most significant."""
    cur = [1.0]
    for theta in thetas:
        f = phi(n, theta)
        cur = [a * fi for a in cur for fi in f]
    return cur


def pair_value(n, delta):
    return (1.0 + cos(delta)) ** n


def block_value(n, deltas):
    out = 1.0
    for d in deltas:
        out *= pair_value(n, d)
    return out


def head_value(n, order, deltas):
    return sum(block_value(n, deltas[i:i + order]) for i in range(0, len(deltas), order))


def head_features(n, order, thetas):
    out = []
    for i in range(0, len(thetas), order):
        out.extend(tensor(n, thetas[i:i + order]))
    return out


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


GRID = [(1, 1), (1, 2), (1, 3), (1, 5), (2, 2), (2, 3), (4, 2), (8, 1)]


def check_b1(rng):
    worst = 0.0
    positive = True
    for n, b in GRID:
        peak = float(2 ** (n * b))
        positive = positive and all(c > 0.0 for c in coeffs(n))
        for _ in range(200):
            a = [rng.uniform(-pi, pi) for _ in range(b)]
            c = [rng.uniform(-pi, pi) for _ in range(b)]
            got = dot(tensor(n, a), tensor(n, c))
            want = block_value(n, [x - y for x, y in zip(a, c)])
            worst = max(worst, abs(got - want) / peak)
    report(worst < 1e-12,
           "B1 tensor feature map equals the block product, (n,b) in %s: max |features - product| / 2^(nb) = %.2e (proof: 0)"
           % (GRID, worst))
    report(positive, "B1 coefficients positive: every block coefficient is a product of positive binomials (proof: K1)")
    lens = all(len(tensor(n, [0.0] * b)) == (2 * n + 1) ** b for n, b in GRID)
    report(lens, "B1 feature length is (2n+1)^b for every (n,b) in the grid")


def check_b2(rng):
    eps = 1e-3
    min_margin = float("inf")
    hull = True
    for n, order, pairs in [(1, 1, 4), (1, 2, 4), (2, 2, 4), (1, 4, 4), (4, 2, 4)]:
        for seq in range(40):
            query = [rng.uniform(-pi, pi) for _ in range(pairs)]
            z = num = wsum = 0.0
            lo, hi = float("inf"), float("-inf")
            for j in range(32):
                if seq % 2 == 1:
                    key = [q + pi + 0.01 * (j - 16) for q in query]
                else:
                    key = [rng.uniform(-pi, pi) for _ in range(pairs)]
                w = 0.0 if j % 4 == 3 else rng.uniform(0.1, 1.0)
                v = rng.uniform(-1.0, 1.0)
                a = w * (eps + head_value(n, order, [q - k for q, k in zip(query, key)]))
                z += a
                num += a * v
                wsum += w
                if w > 0.0:
                    lo, hi = min(lo, v), max(hi, v)
            min_margin = min(min_margin, z / (eps * wsum))
            out = num / z
            hull = hull and (lo - 1e-12 <= out <= hi + 1e-12)
    report(min_margin >= 1.0 - 1e-12,
           "B2 normaliser >= eps * sum(w): min Z / (eps sum w) = %.6f over 200 sequences, half with every pair at phase reversal (proof: >= 1)"
           % min_margin)
    report(hull, "B2 readout inside the hull of the values: every output within [min v, max v]")


def check_b3():
    worst_tie = 0.0
    sep = True
    for n, pairs in [(1, 2), (1, 4), (1, 6), (2, 2), (2, 4), (4, 2), (4, 6), (8, 8)]:
        half = 2.0 * acos(2.0 ** (-1.0 / (2.0 * n)))
        key_a = [0.0 if p % 2 == 0 else pi for p in range(pairs)]
        key_b = [half] * pairs
        sa, sb = head_value(n, 1, key_a), head_value(n, 1, key_b)
        worst_tie = max(worst_tie, abs(sa - sb) / (pairs * 2.0 ** n))
        pa, pb = head_value(n, pairs, key_a), head_value(n, pairs, key_b)
        want = 2.0 ** ((n - 1) * pairs)
        sep = sep and abs(pa) < 1e-9 * max(want, 1.0) and abs(pb - want) < 1e-9 * want
    report(worst_tie < 1e-12,
           "B3 the sum over pairs ties key A (half aligned, half reversed) and key B (every pair at half peak): max relative gap = %.2e (proof: 0)"
           % worst_tie)
    report(sep, "B3 the product over the head separates them: A scores 0, B scores 2^((n-1)P) (proof: exact)")
    n = 2
    worst_sum = 0.0
    worst_prod = 0.0
    for i in range(12):
        a, b, c, d = 0.2 * i, 0.9 + 0.1 * i, 1.7 - 0.15 * i, 0.4 + 0.25 * i

        def mixed(order):
            return (head_value(n, order, [a, c]) - head_value(n, order, [a, d])
                    - head_value(n, order, [b, c]) + head_value(n, order, [b, d]))

        worst_sum = max(worst_sum, abs(mixed(1)))
        want = (pair_value(n, a) - pair_value(n, b)) * (pair_value(n, c) - pair_value(n, d))
        worst_prod = max(worst_prod, abs(mixed(2) - want))
    report(worst_sum < 1e-12 and worst_prod < 1e-9,
           "B3 mixed second difference: order 1 gives %.1e (proof: 0); order 2 equals [g(a)-g(b)][g(c)-g(d)] to %.1e"
           % (worst_sum, worst_prod))


def check_b4(rng):
    worst = 0.0
    for n, b in GRID:
        peak = float(2 ** (n * b))
        for _ in range(20):
            theta = [rng.uniform(-pi, pi) for _ in range(b)]
            f = tensor(n, theta)
            worst = max(worst, abs(dot(f, f) - peak) / peak)
        ints = (comb(2 * n, n) + 2 * sum(comb(2 * n, n - m) for m in range(1, n + 1))) ** b
        if ints != 4 ** (n * b):
            worst = float("inf")
    report(worst < 1e-12,
           "B4 peak and norm: K(0) = <Phi, Phi> = 2^(nb) at every phase: max relative error %.2e; integer coefficient sum = 4^(nb) exact"
           % worst)


def check_b5(rng):
    ok = True
    worst_upper = 0.0
    for n in (1, 2, 4, 8):
        for b in (1, 2, 3, 4):
            for _ in range(500):
                deltas = [rng.uniform(-pi / 2.0, pi / 2.0) for _ in range(b)]
                xs = [(1.0 - cos(d)) / 2.0 for d in deltas]
                sx, sx2 = sum(xs), sum(x * x for x in xs)
                mid = block_value(n, deltas) / 2.0 ** (n * b)
                lower, upper = exp(-n * sx - n * sx2), exp(-n * sx)
                ok = ok and lower <= mid * (1.0 + 1e-12) and mid <= upper * (1.0 + 1e-12)
                soft = exp((n / 2.0) * sum(cos(d) - 1.0 for d in deltas))
                worst_upper = max(worst_upper, abs(soft - upper))
    report(ok and worst_upper < 1e-12,
           "B5 sandwich on the half interval of every pair: e^{-n sum(x + x^2)} <= prod ((1+cos d)/2)^n <= e^{-n sum x} = softmax of the summed cosine at inverse temperature n/2")


def check_b6(rng):
    table = [(1, 1, 3), (1, 2, 9), (1, 3, 27), (1, 4, 81), (2, 1, 5), (2, 2, 25), (2, 3, 125), (4, 2, 81)]
    report(all((2 * n + 1) ** b == want for n, b, want in table),
           "B6 block feature length (2n+1)^b: n=1: 3, 9, 27, 81; n=2: 5, 25, 125; n=4, b=2: 81")
    worst = 0.0
    causal = 0.0
    eps = 1e-3
    for n, order, pairs in [(1, 1, 4), (1, 2, 4), (2, 2, 4), (1, 4, 4), (2, 3, 6)]:
        width = (pairs // order) * (2 * n + 1) ** order
        z = [0.0] * width
        s = [0.0] * width
        w = wv = 0.0
        keys, weights, values = [], [], []
        for _ in range(48):
            key = [rng.uniform(-pi, pi) for _ in range(pairs)]
            wt, v = rng.uniform(0.1, 1.0), rng.uniform(-1.0, 1.0)
            f = head_features(n, order, key)
            for i, fi in enumerate(f):
                z[i] += wt * fi
                s[i] += wt * fi * v
            w += wt
            wv += wt * v
            keys.append(key)
            weights.append(wt)
            values.append(v)
            q = head_features(n, order, key)
            fixed = (eps * wv + dot(q, s)) / (eps * w + dot(q, z))
            zd = nd = 0.0
            for k2, w2, v2 in zip(keys, weights, values):
                a = w2 * (eps + head_value(n, order, [x - y for x, y in zip(key, k2)]))
                zd += a
                nd += a * v2
            worst = max(worst, abs(fixed - nd / zd))
            assert len(z) + len(s) + 2 == 2 * width + 2
        # Causality: the output at the 10th key from the first 10 keys alone.
        z2 = [0.0] * width
        s2 = [0.0] * width
        w2s = wv2 = 0.0
        for k2, wt, v in list(zip(keys, weights, values))[:10]:
            f = head_features(n, order, k2)
            for i, fi in enumerate(f):
                z2[i] += wt * fi
                s2[i] += wt * fi * v
            w2s += wt
            wv2 += wt * v
        q = head_features(n, order, keys[9])
        alone = (eps * wv2 + dot(q, s2)) / (eps * w2s + dot(q, z2))
        zd = nd = 0.0
        for k2, wt, v in list(zip(keys, weights, values))[:10]:
            a = wt * (eps + head_value(n, order, [x - y for x, y in zip(keys[9], k2)]))
            zd += a
            nd += a * v
        causal = max(causal, abs(alone - nd / zd))
    report(worst < 1e-9,
           "B6 fixed state equals the direct sum: max difference = %.2e; state = 2 (P/b) (2n+1)^b + 2 numbers, any length"
           % worst)
    report(causal < 1e-9, "B6 prefix causality: output at key 10 from the first 10 keys alone differs by %.1e (proof: identical)" % causal)


def check_b7():
    worst = 0.0
    widths = []
    for n, b in [(1, 2), (1, 4), (2, 2), (2, 3), (4, 2)]:
        peak = 2.0 ** (n * b)
        for i in range(200):
            d = -pi + 2.0 * pi * i / 199.0
            worst = max(worst, abs(block_value(n, [d] * b) - pair_value(n * b, d)) / peak)
        half = 2.0 * acos(2.0 ** (-1.0 / (2.0 * n * b)))
        at = block_value(n, [half] * b) / peak
        worst = max(worst, abs(at - 0.5))
        widths.append("n=%d b=%d: %.1f deg" % (n, b, half * 180.0 / pi))
    report(worst < 1e-12,
           "B7 on the diagonal a block of b pairs at degree n is one pair at degree nb (max error %.1e); half width 2 acos(2^(-1/2nb)): %s"
           % (worst, ", ".join(widths)))


def main():
    rng = random.Random(20261223)
    check_b1(rng)
    check_b2(rng)
    check_b3()
    check_b4(rng)
    check_b5(rng)
    check_b6(rng)
    check_b7()
    print("%d checks failed" % len(FAILS) if FAILS else "all checks pass")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
