#!/usr/bin/env python3
"""Simulation PR-TAK-SIM: the sums of the toroidal attention accumulator, and what a position carrier lets it address.

Provenance: written in this repository (2026-12-24, thread "Research and redesign the toroidal kernel"). The
predictions it is judged against are part 5 of evidence/review/toroidal-accumulator-r22.txt, committed before this
file was run. The TPPE recurrence and ladder are those of scripts/verify/tppe_swap.py (read from that file).

This is a simulation of arithmetic and of an operator. No model, no weights, no crate code. Standard library only.

Part A, the sums. Four ways to keep the running sums, on the same Q31 feature words:
  A0  floor every product, z and s apart (crates/om-torus/src/kernel.rs RunningQ on main c400cf2)
  A1  round every product to nearest, z and s apart
  A2  round weight x feature once to a word c; z += c; s += c x value, exact
  A3  nothing rounded (the sums of PR 208's block.rs)
Every fixed-point arm is integer arithmetic; each readout is the exact rational quotient of that arm's own sums.
Features: cosine and sine by an integer Taylor series at 2^-160, multiples by exact complex products at 2^-160,
each feature rounded to nearest once. Not the crate's CORDIC: the arms differ in the sums and share these words.

Part B, the carrier. Which stored position a query's phases pick out, under RoPE, under TPPE as coded, and under
independent random phases, for the score summed over pairs, in blocks of two pairs, and multiplied over all pairs. f64.

Usage: python3 scripts/verify/toroidal_accum_sim.py [A|B|C|all]   (C: the post hoc carrier control, not part of 'all')      (under two minutes for all, one core)
"""
import math
import random
import sys
from fractions import Fraction
from math import comb, isqrt

SEED = 20261224
FB = 160  # fractional bits of the feature computation
ONE = 1 << FB
Q = 31
EPS = Fraction(1, 1000)


def rne_shift(x, k):
    """x / 2^k rounded to nearest, ties to even. Exact on Python integers."""
    if k <= 0:
        return x << -k
    q, r = divmod(x, 1 << k)
    half = 1 << (k - 1)
    if r > half or (r == half and q & 1):
        q += 1
    return q


def rne_frac(fr, bits):
    """A Fraction as an integer count of 2^-bits, to nearest, ties to even."""
    n, d = fr.numerator << bits, fr.denominator
    q, r = divmod(n, d)
    if 2 * r > d or (2 * r == d and q & 1):
        q += 1
    return q


def pi_fixed(bits):
    """pi * 2^bits by Machin's formula in integers."""
    guard = bits + 32

    def atan_inv(x):
        t = (1 << guard) // x
        s, k, sign, x2 = t, 1, 1, x * x
        while t:
            t //= x2
            k += 2
            sign = -sign
            s += sign * (t // k)
        return s

    return (4 * (4 * atan_inv(5) - atan_inv(239))) >> 32


PI_BITS = 400
PI_BIG = pi_fixed(PI_BITS)


def cos_sin(theta):
    """(cos, sin) of a Fraction angle in radians, as integers at 2^-FB. Error under 2^-150."""
    t = rne_frac(theta, PI_BITS)                    # angle at 2^-PI_BITS
    t %= 2 * PI_BIG                                 # one turn, exact on the words
    octant, r = divmod(t, PI_BIG >> 2)              # r in [0, pi/4)
    x = r >> (PI_BITS - FB - 16)
    w = FB + 16
    x2 = (x * x) >> w
    c = s_term = None
    c, term, k = 1 << w, 1 << w, 0
    while term:
        k += 2
        term = (term * x2 >> w) // ((k - 1) * k)
        c += -term if (k // 2) & 1 else term
    s, term, k = x, x, 1
    while term:
        k += 2
        term = (term * x2 >> w) // ((k - 1) * k)
        s += -term if (k // 2) & 1 else term
    c >>= 16
    s >>= 16
    h = isqrt((1 << (2 * FB)) // 2)                 # cos(pi/4) at 2^-FB
    for _ in range(octant):                         # rotate by pi/4 per octant
        c, s = (c * h - s * h) >> FB, (s * h + c * h) >> FB
    return c, s


def root_coeffs(n):
    """sqrt(c_m) at 2^-FB for m = 0..n, K1's coefficients."""
    out = []
    for m in range(n + 1):
        c = Fraction(comb(2 * n, n - m) * (1 if m == 0 else 2), 1 << n)
        out.append(isqrt((c.numerator << (2 * FB)) // c.denominator))
    return out


def features(n, theta, roots):
    """The 2n+1 feature words (Q31, to nearest) of a Fraction angle."""
    c1, s1 = cos_sin(theta)
    f = [rne_shift(roots[0], FB - Q)]
    c, s = c1, s1
    for m in range(1, n + 1):
        f.append(rne_shift(roots[m] * c, 2 * FB - Q))
        f.append(rne_shift(roots[m] * s, 2 * FB - Q))
        c, s = (c * c1 - s * s1) >> FB, (s * c1 + c * s1) >> FB
    return f


def word(x):
    return rne_frac(Fraction(x), Q)


EW = rne_frac(EPS, Q)


class Arms:
    """The four sums side by side. Units: A0, A1 words of 2^-31; A2 z 2^-31, s 2^-62; A3 z 2^-62, s 2^-93."""

    def __init__(self, width):
        self.z = [[0] * width for _ in range(4)]
        self.s = [[0] * width for _ in range(4)]
        self.w = [0, 0, 0, 0]
        self.wv = [0, 0, 0, 0]

    def push(self, W, F, V):
        z0, z1, z2, z3 = self.z
        s0, s1, s2, s3 = self.s
        for i, f in enumerate(F):
            p = W * f
            a = p >> Q
            z0[i] += a
            s0[i] += (a * V) >> Q
            b = rne_shift(p, Q)
            z1[i] += b
            s1[i] += rne_shift(b * V, Q)
            z2[i] += b
            s2[i] += b * V
            z3[i] += p
            s3[i] += p * V
        self.w[0] += W
        self.wv[0] += (W * V) >> Q
        self.w[1] += W
        self.wv[1] += rne_shift(W * V, Q)
        self.w[2] += W
        self.wv[2] += W * V
        self.w[3] += W
        self.wv[3] += W * V

    def read(self, arm, Qf):
        """The readout as a Fraction, or None when the normaliser is not positive."""
        dz = sum(q * z for q, z in zip(Qf, self.z[arm]))
        ds = sum(q * s for q, s in zip(Qf, self.s[arm]))
        if arm in (0, 1):                       # z, s, w, wv at 2^-31
            Z, num, unit = EW * self.w[arm] + dz, EW * self.wv[arm] + ds, 1
        elif arm == 2:                          # z 2^-31, s 2^-62, w 2^-31, wv 2^-62
            Z, num, unit = EW * self.w[2] + dz, EW * self.wv[2] + ds, 1 << Q
        else:                                   # z 2^-62, s 2^-93, w 2^-31, wv 2^-62
            Z, num, unit = (EW * self.w[3] << Q) + dz, (EW * self.wv[3] << Q) + ds, 1 << Q
        if Z <= 0:
            return None
        return Fraction(num, Z * unit)


def tppe_points(n):
    """theta_fast and theta_slow at positions 0..n-1: scripts/verify/tppe_swap.py tppe_points, without the radius."""
    fast = slow = 0.0
    out = []
    for _ in range(n):
        out.append((fast, slow))
        s = math.sin(fast - 2 * slow)
        fast, slow = fast + 0.1 - 0.3 * s, slow + 0.05 + 0.15 * s
    return out


def fmt(x):
    return "Z<=0     " if x is None else f"{x:9.2e}"


def part_a():
    print("PART A. The sums. eps 1e-3. 'out' = worst distance outside the hull of the stored values; 'off' = worst")
    print("distance from A3's readout. Worst over the reversal query and 16 seeded queries. Z<=0: no readout.")
    rng = random.Random(SEED)
    checkpoints = [1_000, 10_000, 100_000]
    tp = tppe_points(checkpoints[-1])
    for n in (2, 8, 24):
        roots = root_coeffs(n)
        qangles = [Fraction(rng.uniform(0, math.tau)) for _ in range(16)]
        for name in ("equal", "rope", "tppe"):
            r2 = random.Random(SEED + n)
            arms = Arms(2 * n + 1)
            lo = hi = None
            first = None
            fixed = None
            for p in range(checkpoints[-1]):
                if name == "equal":
                    theta, wgt, val = Fraction(0), Fraction(3, 2) / checkpoints[-1], Fraction(7, 10)
                    if fixed is None:
                        fixed = features(n, theta, roots)
                    F = fixed
                else:
                    theta = Fraction(p) if name == "rope" else Fraction(tp[p][0])
                    wgt, val = Fraction(r2.uniform(0.25, 0.75)), Fraction(r2.uniform(-1, 1))
                    F = features(n, theta, roots)
                if first is None:
                    first = theta
                W, V = word(wgt), word(val)
                arms.push(W, F, V)
                v = Fraction(V, 1 << Q)
                lo = v if lo is None else min(lo, v)
                hi = v if hi is None else max(hi, v)
                if p + 1 in checkpoints:
                    queries = [features(n, first + Fraction(PI_BIG, 1 << PI_BITS), roots)]
                    queries += [features(n, a, roots) for a in qangles]
                    out, off = [0.0] * 4, [0.0] * 4
                    for Qf in queries:
                        ref = arms.read(3, Qf)
                        for a in range(4):
                            r = arms.read(a, Qf)
                            if r is None:
                                out[a] = off[a] = None
                                continue
                            if out[a] is not None:
                                out[a] = max(out[a], float(max(lo - r, r - hi, 0)))
                                off[a] = max(off[a], float(abs(r - ref)))
                    line = f"n={n:2} {name:5} N={p + 1:6}"
                    for a in range(4):
                        line += f" | A{a} out {fmt(out[a])} off {fmt(off[a])}"
                    print(line, flush=True)
    print()
    print("Small weights: every weight 1e-8 (21 units of 2^-31), 1,000 keys, RoPE phases, values in [-1, 1].")
    for n in (2, 8, 24):
        roots = root_coeffs(n)
        r2 = random.Random(SEED + 100 + n)
        arms = Arms(2 * n + 1)
        lo, hi = Fraction(2), Fraction(-2)
        for p in range(1000):
            V = word(r2.uniform(-1, 1))
            arms.push(word(1e-8), features(n, Fraction(p), roots), V)
            lo, hi = min(lo, Fraction(V, 1 << Q)), max(hi, Fraction(V, 1 << Q))
        qs = [features(n, Fraction(rng.uniform(0, math.tau)), roots) for _ in range(64)]
        line = f"n={n:2}"
        for a in range(4):
            worst, bad = 0.0, 0
            for Qf in qs:
                r = arms.read(a, Qf)
                if r is None:
                    bad += 1
                else:
                    worst = max(worst, float(max(lo - r, r - hi, 0)))
            line += f" | A{a} out {worst:9.2e} Z<=0 in {bad:2} of 64"
        print(line, flush=True)
    print()
    print("Leak rho = 2^-12, n = 2. One key (weight 1, phase 2.5 rad, value 0.7), then 200,000 keys of weight 0.")
    n = 2
    roots = root_coeffs(n)
    F = features(n, Fraction(5, 2), roots)
    W, V = word(1), word(Fraction(7, 10))
    keep = (1 << Q) - (1 << (Q - 12))
    z = [(W * f) >> Q for f in F]
    s = [(((W * f) >> Q) * V) >> Q for f in F]
    w, wv = W, (W * V) >> Q
    marks = {1_000: None, 20_000: None, 100_000: None, 200_000: None}
    Qsame = F
    for t in range(1, 200_001):
        z = [(x * keep) >> Q for x in z]
        s = [(x * keep) >> Q for x in s]
        w, wv = (w * keep) >> Q, (wv * keep) >> Q
        if t in marks:
            Z = EW * w + sum(q * x for q, x in zip(Qsame, z))
            num = EW * wv + sum(q * x for q, x in zip(Qsame, s))
            r = "Z<=0" if Z <= 0 else f"{float(Fraction(num, Z)):.6f}"
            print(f"  L0 (multiply every sum, floor) after {t:6} empty keys: weight sum {w:10} units, z {z}, "
                  f"readout at the key's phase {r}", flush=True)
    # L1: forward decay. Keys of weight 0 change the gain and nothing else; the sums are the first key's, exact.
    z3 = [W * f for f in F]
    s3 = [W * f * V for f in F]
    Z = (EW * W << Q) + sum(q * x for q, x in zip(Qsame, z3))
    num = (EW * W * V << Q) + sum(q * x for q, x in zip(Qsame, s3))
    r = Fraction(num, Z << Q)
    print(f"  L1 (forward decay, sums untouched) after 200000 empty keys: readout {float(r):.12f}; "
          f"equal to the stored value word exactly: {r == Fraction(V, 1 << Q)}")


def part_b(control=False):
    P, NMAX = 32, 16384
    rng = random.Random(SEED + 7)
    tp = tppe_points(NMAX)
    up = (P + 1) // 2
    ladder = [10000.0 ** (-(i // 2) / up) for i in range(P)]
    if not control:
        print("PART B. The carrier. 32 pairs, weight 1 a key, 48 seeded targets a cell, f64. share = weight on the wanted")
        print("position. Columns: median share x N; median mass within 8 positions; median count of other positions")
        print("scoring within 1% of the target. bound = 2 sqrt(pi n), part 5 B-P1.")
        carriers = {
            "rope": [[p * 1e7 ** (-i / P) for i in range(P)] for p in range(NMAX)],
            "tppe": [[(tp[p][0] if i % 2 == 0 else tp[p][1]) * ladder[i] for i in range(P)] for p in range(NMAX)],
            "rand": [[rng.uniform(0, math.tau) for _ in range(P)] for _ in range(NMAX)],
        }
    else:
        # Part C, written AFTER part B was read (the audit of the card's part 10). RoPE and TPPE differ in three
        # things at once in part B: the top rate (1 rad a position against 0.1 and 0.05), the ladder (1e7 over 32
        # steps against 1e4 over 16, each used twice) and the recurrence (linear against the locked one).
        # These arms change one at a time. Same seeds, targets and columns as part B.
        print("PART C (control, post hoc). Columns as part B.")
        print("  rope01   RoPE's ladder, rate 0.1 rad a position            (RoPE slowed to TPPE's top rate)")
        print("  lin      TPPE's ladder and its mean rates 0.1 / 0.05, no lock (TPPE without its recurrence)")
        print("  tppe     as part B")
        print("  tppe10   TPPE's phases times 10                              (TPPE raised to RoPE's top rate)")
        print("  lin10    lin times 10")
        lin = [[(0.1 if i % 2 == 0 else 0.05) * p * ladder[i] for i in range(P)] for p in range(NMAX)]
        tpp = [[(tp[p][0] if i % 2 == 0 else tp[p][1]) * ladder[i] for i in range(P)] for p in range(NMAX)]
        carriers = {
            "rope01": [[0.1 * p * 1e7 ** (-i / P) for i in range(P)] for p in range(NMAX)],
            "lin": lin,
            "tppe": tpp,
            "tppe10": [[10.0 * a for a in row] for row in tpp],
            "lin10": [[10.0 * a for a in row] for row in lin],
        }
    degrees = (1, 4, 16, 32)

    def med(v):
        v = sorted(v)
        return v[len(v) // 2]

    for cname, ang in carriers.items():
        cs = [[math.cos(a) for a in row] for row in ang]
        sn = [[math.sin(a) for a in row] for row in ang]
        for N in ((1024, 16384) if control else (256, 1024, 4096, 16384)):
            r2 = random.Random(SEED + N)
            targets = [r2.randrange(N) for _ in range(48)]
            res = {(k, n): ([], [], []) for k in ("sum", "blk2", "prod") for n in degrees}
            for t in targets:
                ct, st = cs[t], sn[t]
                sc = {key: [0.0] * N for key in res}
                for j in range(N):
                    cj, sj = cs[j], sn[j]
                    x = [1.0 + ct[p] * cj[p] + st[p] * sj[p] for p in range(P)]
                    x = [v if v > 0.0 else 0.0 for v in x]
                    x4 = [(v * v) ** 2 for v in x]
                    x16 = [(v * v) ** 2 for v in x4]
                    x32 = [v * v for v in x16]
                    for n, xs in zip(degrees, (x, x4, x16, x32)):
                        sc[("sum", n)][j] = sum(xs)
                        sc[("blk2", n)][j] = sum(xs[k] * xs[k + 1] for k in range(0, P, 2))
                    lg = sum(math.log(v) if v > 0.0 else -1e9 for v in x)
                    for n in degrees:
                        sc[("prod", n)][j] = n * lg          # log of the product over all pairs
                for key, arr in sc.items():
                    if key[0] == "prod":
                        top = arr[t]
                        arr = [math.exp(a - top) if a - top > -700 else 0.0 for a in arr]
                    tot = sum(arr)
                    near = sum(arr[max(0, t - 8): t + 9])
                    close = sum(1 for j, a in enumerate(arr) if j != t and a >= 0.99 * arr[t])
                    res[key][0].append(arr[t] / tot)
                    res[key][1].append(near / tot)
                    res[key][2].append(close)
            for n in degrees:
                line = f"{cname:6} N={N:5} n={n:2} bound {2 * math.sqrt(math.pi * n):5.1f}" if control else \
                    f"{cname} N={N:5} n={n:2} bound {2 * math.sqrt(math.pi * n):5.1f}"
                for k in ("sum", "blk2", "prod"):
                    sh, nr, cl = res[(k, n)]
                    line += f" | {k} {med(sh) * N:9.3g} {med(nr):6.3f} {med(cl):5d}"
                print(line, flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("A", "all"):
        part_a()
    if which in ("B", "all"):
        if which == "all":
            print()
        part_b()
    if which == "C":
        part_b(control=True)
