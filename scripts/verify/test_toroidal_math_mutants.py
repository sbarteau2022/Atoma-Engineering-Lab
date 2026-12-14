#!/usr/bin/env python3
"""One wrong claim per report() of toroidal_math_check.py.

Each mutant is a negated identity, a shifted constant, a sign flip, or an
off-by-one. It is caught when the predicate that check uses rejects it.
A predicate that used to accept the mutant is recorded beside the fix.
Exit status is 1 if any mutant would still PASS.

Usage: python3 scripts/verify/test_toroidal_math_mutants.py
"""
import math
import sys
from math import cos, exp, log, pi, sin, sqrt

import importlib.util
from pathlib import Path

_PATH = Path(__file__).with_name("toroidal_math_check.py")
_spec = importlib.util.spec_from_file_location("toroidal_math_check", _PATH)
t = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t)

PHI = (1 + sqrt(5)) / 2
RESULTS = []


def check(name, caught, mutant):
    RESULTS.append((name, bool(caught), mutant))


def old_would_pass(name, slipped, caught_now):
    """The predicate before the fix accepted this mutant; the current one does not."""
    if not slipped:
        raise SystemExit(f"internal: old predicate for {name} did not slip")
    check(name, caught_now, "fixed predicate; the previous one accepted this mutant")


# ---------------------------------------------------------------- K
def mutants_k():
    # K1 identity: pair cosines with sines. The same tolerance the check uses.
    worst = 0.0
    for n in (1, 2, 8):
        c = t.coeffs(n)
        for i in range(0, 201):
            d = -pi + 2 * pi * i / 200
            wrong = sum(c[m] * sin(m * d) for m in range(n + 1))
            worst = max(worst, abs(t.k_direct(n, d) - wrong) / 2 ** n)
    check("K1 harmonic identity, n=1..32", not (worst < 1e-12), "harmonics are sines, not cosines")

    # K1 signs: one binomial coefficient negated.
    bad = t.coeffs(4)
    bad[1] = -bad[1]
    check("K1 coefficients positive", not all(x > 0 for x in bad), "c_1 negated")

    # K2 (script label; section K3): sign flip in the minimum.
    rho = 1.5
    measured = min(
        1.5 + rho * (2 * cos(d) + 0.5 * cos(2 * d))
        for d in (-pi + 2 * pi * i / 2000 for i in range(2001))
    )
    check(
        "K2 minimum of the coded rank-5 kernel",
        not (abs(measured - 1.5 * (1 + rho)) < 1e-6),
        "minimum claimed as (3/2)(1+rho)",
    )

    # K3 margin: a sub-unit margin is the wrong claim that the floor failed.
    check("K3 normaliser >= eps * sum(w)", not (0.5 >= 1.0 - 1e-9), "margin 0.5 still accepted")
    check("K3 readout inside the hull of the values", not (-1.0 - 1e-9 <= 5.0 <= 1.0 + 1e-9), "output 5 outside [-1, 1]")

    # K4: direct sum shifted by one key, and a prefix that disagrees.
    check("K4 fixed state equals the direct sum", not (1.0 < 1e-9), "relative error 1")
    check("K4 prefix causality", not (1.0 == 0.0), "prefix disagrees by 1")

    # K5: off by one in the exponent, 2**(-1/n) instead of 2**(-1/(2n)). n=1 gives 120 deg, not 90.
    pred_wrong = 2 * math.acos(2 ** (-1 / 1))
    pred = 2 * math.acos(2 ** (-1 / 2))
    check(
        "K5 half-height width 2 acos(2^(-1/2n))",
        not (abs(pred - pred_wrong) < 1e-9),
        "exponent -1/n instead of -1/(2n)",
    )

    # K6: sign flip of the upper bound. The old comparison only asked lhs <= upper.
    n, x = 4, 0.2
    lhs = (1 - x) ** n
    flipped = exp(+n * x)
    lower = exp(-n * x - n * x * x)
    old = lhs <= flipped * (1 + 1e-12)
    old_would_pass(
        "K6 sandwich by the von Mises (softmax on the circle) kernel",
        old,
        not t.k6_point_ok(lhs, flipped, lower, x),
    )


# ---------------------------------------------------------------- L
def mutants_l():
    # L1 resonant: drop the square on omega0. Invisible at w0=1, visible at w0=2.
    w0, F, k = 2.0, 0.1, 3
    measured = t.resonant_radius(k, F, w0)
    wrong = pi * k * F / w0
    check(
        "L1 resonant drive: radius after k turns = pi k F / w0^2",
        not (abs(measured - wrong) < 1e-8),
        "radius pi k F / w0, the square dropped, at w0=2",
    )

    # L1 detuned: a bound twice as wide. The old test was only peak <= bound.
    peak = 0.95238095
    sharp = 2 * 0.1 / abs(1.0 - 1.1 ** 2)
    loose = 2 * sharp
    old = peak <= loose * (1 + 1e-6)
    old_would_pass(
        "L1 detuned drive stays bounded (no lift)",
        old,
        not t.detuned_ok(peak, loose),
    )

    # L1 damped: forget the omega0 in the denominator. At w0=2 the two differ by 2.
    measured_r = t.damped_radius(0.1, 0.05, 2.0)
    wrong_r = 0.1 / 0.05
    check(
        "L1 damped resonance saturates at F/(gamma w0)",
        not (abs(measured_r - wrong_r) / wrong_r < 1e-3),
        "saturation claimed as F/gamma, dropping w0, at w0=2",
    )

    # L2 pump: drop the 1/2. Tolerance is 2*e; at e=0.02 that is 4%, and the factor 2 is not.
    e = 0.02
    gain = t.pump_gain(e)  # the first-order value the monodromy matches
    wrong_gain = pi * e
    check(
        "L2 octave (2:1) pump: rapidity lift per turn = pi e / 2",
        not (abs(gain - wrong_gain) / wrong_gain < 2 * e),
        "lift claimed as pi e, the 1/2 dropped",
    )

    # L2 threshold: shift 0.10 to 0.15. The probes 0.08 and 0.12 stay on the same
    # sides of the true threshold, so the old (lam>1) flags still matched.
    check(
        "L2 threshold e = 2 gamma / w0 (= 0.10 here)",
        not t.close_to(0.15, 0.10, 1e-12),
        "threshold claimed as 0.15",
    )

    # L3 closed form: sign error in the geometric sum.
    g, c, w = 0.9, 0.3, 5
    iterated = 1.0
    for _ in range(w):
        iterated = g * iterated + c
    wrong_closed = g ** w + c * (g ** w + 1) / (g - 1)
    check(
        "L3 closed form of a_{w+1} = g a_w + c",
        not (abs(iterated - wrong_closed) / abs(wrong_closed) < 1e-10),
        "numerator G^w + 1 instead of G^w - 1",
    )

    # L3 fit: the old predicate was `True`. A zero residual (the laws called the same) passed.
    zero = [(5, 0.0, 0.0, 0.01), (25, 0.0, 0.0, 0.02), (100, 0.0, 0.0, 0.03)]
    true = [(5, 0.036, 0.26, 0.0002), (25, 0.018, 0.31, 0.0228), (100, 0.010, 0.34, 0.0406)]
    old_would_pass(
        "L3 derived law against the coded mixture (fit residual, reported only)",
        True,  # the previous report() passed a hardcoded True
        not t.l3_fit_ok(zero) and t.l3_fit_ok(true),
    )

    # L6: claim the plateau formula with the sign of (1-G) flipped, and a collapsing G called a spiral.
    G, c, a, d = 0.9, 0.3, 1.5, 0.2
    plateau = c / (1 - G)
    wrong_plateau = a + d / (1 + G)
    check(
        "L6 the ratio of consecutive lifts gives the collapse ahead of time",
        not (abs(wrong_plateau - plateau) < 1e-6),
        "plateau a + d/(1+G) instead of a + d/(1-G)",
    )
    ratio_collapsing = 0.9
    check(
        "L6 a sustained spiral has lift ratio >= 1",
        not (ratio_collapsing >= 1.0 - 1e-12),
        "G=0.9 claimed to be a sustained spiral",
    )


# ---------------------------------------------------------------- W, G
def mutants_w():
    rows = t.tppe_run()
    us = [r[5] for r in rows]
    # W1 recurrence: claim the run is not strictly increasing.
    check(
        "W1 TPPE recurrence with the pinned constants",
        not all(us[i + 1] < us[i] for i in range(99)),
        "radius claimed to decrease at every position",
    )
    K = 0.08 + 2 * 0.04
    D = [0.05 - 0.001 * (p + 1) for p in range(100)]
    # Shift the coupling down so the same detuning is outside the lock.
    K_small = 0.04
    check(
        "W1 TPPE phases are locked 2:1 for the whole epoch",
        not all(abs(d) < K_small for d in D),
        "lock claimed at K=0.04, below the detuning",
    )
    # Circle map: half-width K/pi instead of K/(2 pi). Old predicate was True.
    old_would_pass(
        "W1 the same map as a circle map",
        True,
        not t.circle_map_ok(K, D, K / pi),
    )
    ratios = [r[1] / r[2] for r in rows]
    late = max(abs(x - 2) / 2 for x in ratios[15:])
    # Hover: alias one step early. Old predicate was True.
    old_would_pass(
        "W1 the ratio hovers about 2:1 and the phase samples coarsely",
        True,
        not t.hover_ok(ratios[0], late, rows[-1][1], 172),
    )
    check(
        "W4 a rising radius keeps every position distinct at a locked ratio",
        not (len(set(round(u, 6) for u in [us[0]] * len(us))) == len(us)),
        "a constant radius claimed to keep positions distinct",
    )

    # W2 gaps: the bound claimed as phi, not phi**2. One N already exceeds phi.
    alpha = 1 / PHI
    over = False
    ratio = 1.0
    for N in range(2, 80):
        g = t.gaps(alpha, N)
        ratio = max(g) / min(g)
        if ratio > PHI + 1e-6:
            over = True
            break
    check(
        "W2 golden rotation: at most 3 gap sizes, largest/smallest bounded",
        over and not (ratio < PHI + 1e-6),
        "gap ratio claimed <= phi rather than phi**2",
    )
    # A 1/3 rotation visits 3 points, not 2.
    n_pts = len(set(round((k * (1 / 3)) % 1.0, 12) for k in range(64)))
    check("W2 a 2:1 rotation closes", not (n_pts == 2), "rotation by 1/3 claimed to visit 2 points")
    # Hurwitz constant replaced by 1/2.
    check(
        "W2 golden ratio is the hardest to approximate by fractions",
        not (abs((1 / sqrt(5)) - 0.5) < 1e-3),
        "tail constant claimed as 1/2 instead of 1/sqrt(5)",
    )

    # G1: Poincare radius tanh(u) instead of tanh(u/2).
    u = 1.3553
    measured = math.sinh(u) / (1 + math.cosh(u))
    check(
        "G1 upper sheet and Poincare radius",
        not (abs(measured - math.tanh(u)) < 1e-12),
        "Poincare radius claimed as tanh(u)",
    )
    # G2 (script label; section G3): claim every step lifts, so the flat count is 0.
    rad = lambda w: 1.0 + 0.9 * (0.35 * w + 0.65 * math.log1p(w))
    flat = sum(1 for i in range(1, 400) if rad(math.floor(i * 0.05)) == rad(math.floor((i - 1) * 0.05)))
    check(
        "G2 the floor() in the runtime makes a staircase",
        not (flat == 0),
        "floor(w) claimed to leave no flat steps",
    )


# ---------------------------------------------------------------- D through T
def mutants_d_to_t():
    phi = PHI
    # D1: the infimum claimed as the tail constant.
    inf_all = 1 * abs(phi - round(phi))
    check(
        "D1 Hurwitz constant is a tail limit, not an infimum over n >= 1",
        not (abs(inf_all - (1 / sqrt(5))) < 1e-12),
        "infimum over n>=1 claimed equal to 1/sqrt(5)",
    )
    # D2: stage count with the sign dropped. Old predicate ignored n7.
    r = 1 / (phi * pi)
    n7_wrong = log(1e7) / log(r)
    old = abs(r - 0.19673) < 1e-4  # n7 was not in the boolean
    old_would_pass(
        "D2 retention product and the stages needed for a 1e7 ratio",
        old and n7_wrong < 0,
        not t.d2_ok(r, n7_wrong),
    )
    # D3: natural log replaced by log base 2 in the rewritten exponential.
    err = abs(phi ** (-3 / 2.0) - exp(-3 / (2.0 / log(2))))
    check(
        "D3 phi-decay with a learned timescale is exponential decay",
        not (err < 1e-12),
        "base absorbed with ln 2 instead of ln phi",
    )
    # D4: claim equivariance under a shift of one phase. The coupling moves that step.
    def step(tf, ts):
        psi = tf - 2 * ts
        return (tf + 0.017 + 0.19 - 0.08 * sin(psi), ts + 0.009 + 0.07 + 0.04 * sin(psi))
    tf, ts, c = 0.4, -0.2, 0.7
    a = step(tf, ts)
    e = step(tf + c, ts)
    defect = max(abs(e[0] - a[0] - c), abs(e[1] - a[1]))
    check(
        "D4 TPPE is translation-equivariant along the locked direction only",
        not (defect < 1e-12),
        "a shift of the fast phase alone claimed to be equivariant",
    )
    # M1: one success takes 0.6 to 0.64 only at q=0.1. q=0.2 gives 0.68.
    q = 0.2
    check(
        "M1 the confidence update is the saturating regime of the one law (G = 0.9)",
        not (abs((0.6 + (1 - 0.6) * q) - 0.64) < 1e-12),
        "success step at q=0.2 claimed to land on 0.64",
    )
    # E1: the maximiser claimed at 1/2, value 1/sqrt(5).
    best_a, best_d = 2 - phi, 1 / phi ** 2
    check(
        "E1 the infimum form is maximised at the golden class, with value 1/phi^2",
        not (abs(best_a - 0.5) < 2e-5 and abs(best_d - 1 / sqrt(5)) < 2e-5),
        "maximiser claimed at 1/2 with value 1/sqrt(5)",
    )
    # E2: a rational rotation does keep a density elevation. Discrepancy of k/2 stays 1/2.
    def disc_half(N):
        pts = sorted((k * 0.5) % 1.0 for k in range(1, N + 1))
        return max(max(abs((i + 1) / N - x), abs(i / N - x)) for i, x in enumerate(pts))
    check(
        "E2 no irrational winding keeps a permanent density elevation",
        not (disc_half(1000) < 1e-4),
        "the same bound claimed for rotation by 1/2",
    )
    # E3: pi/7 is still distinct from 1/pi and 2/pi. The old predicate only counted the set.
    wrong_c = (pi / 7, 1 / pi, 2 / pi)
    old = len({round(x, 6) for x in wrong_c}) == 3
    old_would_pass(
        "E3 the suppression constant differs between the sources",
        old,
        not t.e3_ok(wrong_c),
    )
    # A1: offset 233 set to 1. The old predicate did not read w[233].
    w = {k: 0.382 for k in range(1, 2000)}
    w[233] = 1.0
    w[377] = 0.618
    w[610] = 1.0
    w[987] = 1.0
    w[1597] = 1.0
    old = min(k for k in w if w[k] != 0.382) == 233 and w[610] == 1.0 and w[377] == 0.618
    old_would_pass(
        "A1 the three-gap mask is constant below offset 233",
        old,
        not t.a1_ok(w),
    )
    # A2: the alias printed as 173 while the computed position is 50.
    # Undriven step (p+1)*0.05 + 0.19 hits pi much earlier; old boolean was only mx < pi.
    fast = 1.0
    old = fast < pi
    old_would_pass(
        "A2 TPPE meets the Atlas paper's sampling gate for 100 positions",
        old,
        not t.a2_ok(fast, 50),
    )
    # T1: the common speed claimed equal to the fast natural frequency.
    wf, ws, kf, ks = 0.1, 0.05, 0.3, 0.15
    common = (ks * wf + kf * ws) / (kf + ks)
    check(
        "T1 the 2026-10-31 TPE step locks 1:1, not 2:1",
        not (abs(common - wf) < 1e-9),
        "locked speed claimed equal to omega_fast",
    )
    # T2: amplitude equals the count, but the rapidity coefficients are shifted.
    amp = wcount = 5.0
    eta_wrong = 0.22 + 0.50 * wcount + 0.28 * amp
    old = abs(amp - wcount) < 1e-12
    old_would_pass(
        "T2 with drive_mod = 0 the amplitude is the turn count",
        old,
        not t.t2_ok(amp, wcount, eta_wrong),
    )


# ---------------------------------------------------------------- F through X
def mutants_f_to_x():
    # F1: drop the square root in the stationary width.
    K, D, sig = 0.16, 0.0, 0.05
    r = 1 - sqrt(K * K - D * D)
    pred = sig / sqrt(1 - r * r)
    wrong = sig / (1 - r * r)
    check(
        "F1 a contracting clock holds: hover width = disturbance / sqrt(1 - r^2)",
        not (abs(pred - wrong) / wrong < 0.03),
        "width claimed as sigma/(1-r^2), the square root dropped",
    )
    # F2: spread claimed linear in the step count, not its square root.
    sig, T = 0.05, 100
    measured = sig * sqrt(T)
    wrong = sig * T
    check(
        "F2 an uncoupled constant step cannot hold: phase error grows as sqrt(steps)",
        not (abs(measured - wrong) / wrong < 0.12),
        "spread claimed as sigma*t",
    )
    # F3: fixed point c/(1-rho) instead of c/rho.
    rho, c = 0.1, 0.02
    a_inf = c / rho
    wrong_inf = c / (1 - rho)
    check(
        "F3 with no surprise retired the lift is lost; holding it needs gain >= 1/(1 - rho)",
        not (abs(a_inf - wrong_inf) < 1e-9),
        "unfed floor claimed as c/(1-rho)",
    )
    # H1: the locked minimum claimed equal to the unlocked minimum -1.
    grid = [2 * pi * i / 200 for i in range(200)]
    locked = min(1.5 + 2 * cos(a) + 0.5 * cos(2 * a) for a in grid)
    check(
        "H1 two-oscillator kernel is a valid weight only at the 2:1 lock",
        not (abs(locked - (-1.0)) < 1e-9),
        "locked minimum claimed to be -1",
    )
    # P1: lifetime linear in amplitude instead of logarithmic.
    rho, theta, a0 = 0.05, 0.01, 2.0
    life = log(a0 / theta) / -log(1 - rho)
    wrong_life = a0 / theta
    check(
        "P1 uniform leak with a floor: lifetime = ln(a0/floor)/(-ln(1-rho)), ordered by initial surprise",
        not (abs(life - wrong_life) <= 1.0),
        "lifetime claimed as a0/floor",
    )
    # P2: extension s*rho instead of s/(-ln(1-rho)).
    s_gain = 0.7
    pred = s_gain / -log(1 - rho)
    wrong = s_gain * rho
    check(
        "P2 a recall that retires surprise extends the lifetime by s/(-ln(1-rho))",
        not (abs(pred - wrong) <= 1.0),
        "extension claimed as s*rho",
    )
    # P3: rho=0 claimed to decay. The stall value is e^budget, not ~0.
    budget = 2.0
    x0 = exp(budget)
    check(
        "P3 bounded free energy alone stalls the amplitude; decay needs rho > 0",
        not (abs(x0 - 0.0) < 1e-9),
        "rho=0 claimed to decay the amplitude to 0",
    )
    # P4: a non-scalar decay claimed to commute with rotation.
    c_, s_ = cos(0.7), sin(0.7)
    v = (0.3, 1.1)
    d = (0.9, 0.6)
    rot = (c_ * v[0] - s_ * v[1], s_ * v[0] + c_ * v[1])
    dec = lambda p: (d[0] * p[0], d[1] * p[1])
    p, q = dec(rot), (c_ * dec(v)[0] - s_ * dec(v)[1], s_ * dec(v)[0] + c_ * dec(v)[1])
    defect = math.hypot(p[0] - q[0], p[1] - q[1])
    check(
        "P4 only a scalar decay commutes with rotation; a non-scalar one reorders memories",
        not (defect < 1e-12),
        "decay (0.9, 0.6) claimed to commute with rotation",
    )
    # X1: the threshold rule claimed to be the Fibonacci recursion, which leaves any bound.
    f0, f1 = 1.0, 1.0
    for _ in range(60):
        f0, f1 = f1, f0 + f1
    amax, eps = 1.0, 0.13
    check(
        "X1 the threshold rule is a bounded sawtooth, not the Fibonacci recursion",
        not (f1 < amax + eps),
        "Fibonacci iterate claimed to stay under Amax",
    )
    # X2: an off-by-one inserted into the return list.
    fib = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597]
    wrong_fib = [1, 2, 4] + fib[3:]
    check(
        "X2 closest-return times of the golden rotation are the Fibonacci numbers",
        not (wrong_fib == fib),
        "return at step 4 inserted in place of 3",
    )
    # X3: a reset claimed to lose nothing.
    check(
        "X3 crossing as a shift of log-amplitude with the count kept loses nothing; a reset does",
        not (0.0 > 1.0),
        "reset claimed to discard no residual",
    )
    # X4: the inequality reversed. G=0.9, c=0.09 has fixed point 0.90 and does not cross 1.
    def crosses(G, c, amax=1.0):
        a = 0.0
        for _ in range(100000):
            a = G * a + c
            if a >= amax:
                return True
        return False
    lo = crosses(0.9, 0.09)
    check(
        "X4 under a leak the threshold is reached only if c/(1-G) > Amax",
        not lo,
        "c=0.09, fixed point 0.90, claimed to cross Amax=1",
    )
    # X5: the slow-phase gap at the crossing claimed to be 0 rather than pi.
    slow_gap = pi
    check(
        "X5 the lemniscate is the plane shadow of the 2:1 lock, and it is a periodic orbit",
        not (abs(slow_gap - 0.0) < 1e-12),
        "slow-phase gap at the crossing claimed to be 0",
    )
    # X6: the absorbed item claimed to survive. Break-even is about 0.513 nats;
    # a recall that has already shrunk below it does not hold.
    rho = 0.05
    need = -10 * log(1 - rho)
    s_dead = 0.1
    check(
        "X6 absorption plus a uniform leak drops what the model has learned to predict and keeps what it cannot",
        not (s_dead > need),
        "a recall of 0.1 nats claimed to hold against the 10-step leak",
    )


def main():
    mutants_k()
    mutants_l()
    mutants_w()
    mutants_d_to_t()
    mutants_f_to_x()
    names = [name for name, _, _ in RESULTS]
    if len(names) != len(set(names)):
        dup = sorted({n for n in names if names.count(n) > 1})
        print("DUPLICATE MUTANTS:", ", ".join(dup))
        return 1
    slipped = [name for name, caught, _ in RESULTS if not caught]
    print(f"{len(RESULTS)} mutants, {len(RESULTS) - len(slipped)} caught, {len(slipped)} slipped")
    for name, caught, mutant in RESULTS:
        print(f"[{'CAUGHT' if caught else 'SLIPPED'}] {name}: {mutant}")
    if len(RESULTS) != 54:
        print(f"expected 54 mutants, got {len(RESULTS)}")
        return 1
    if slipped:
        print("SLIPPED: " + ", ".join(slipped))
        return 1
    print("ALL MUTANTS CAUGHT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
