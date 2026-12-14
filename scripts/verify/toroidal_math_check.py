#!/usr/bin/env python3
"""Numeric checks for the derivations in ONE_MIND.md sections 3.7.1 to 3.7.6.

Provenance: written in this repository for section 3.7.1; the TPPE constants
are read from PLE-Harness runtime/globalmind-runtime
contracts/tppe-layer3-candidate-v2.contract and src/tppe.rs (read-only source).

Standard library only, no random numbers except one fixed seed, f64 throughout.
Each check prints its measured value beside the value the proof predicts and
ends PASS or FAIL. Exit status is 1 if any check fails.

Usage: python3 scripts/verify/toroidal_math_check.py
"""
import math
import os
import random
import struct
import sys
from math import comb, cos, sin, pi, log, exp, tanh, sqrt, hypot

FAILS = []


def affine(a, g, c):
    return g * a + c


def half_turn():
    return 0.5


def tail_best(alpha, Q):
    best = 1e9
    for q in range(100, Q):
        p = round(alpha * q)
        best = min(best, q * q * abs(alpha - p / q))
    return best


def recur(a, G, c):
    return G * a + c


def draw_success(rng, p0):
    return rng.random() < p0


def unfed(a, rho, c):
    return (1.0 - rho) * a + c


def saw(a, amax, delta, eps):
    return a - amax + delta if a >= amax else a + eps


def log_shift(u, supply, octave):
    u = u + supply
    k = 0
    if u >= octave:
        u -= octave
        k = 1
    return u, k


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


def close_to(measured, claimed, tol):
    """True when the measured value matches the claimed one within tol."""
    return abs(measured - claimed) <= tol


def k6_point_ok(lhs, upper, lower, x):
    """Sandwich at one angle. The upper bound has to be the decaying one:
    a sign flip exp(+n x) is above 1 and is rejected, not merely any number
    the left side happens to sit under."""
    upper_ok = lhs <= upper * (1 + 1e-12) and upper <= 1.0
    if x > 0.5:
        return upper_ok
    return upper_ok and lhs >= lower * (1 - 1e-12)


def resonant_radius(k, force, w0):
    return pi * k * force / w0 ** 2


def detuned_bound(force, w0, wd):
    return 2 * force / abs(w0 ** 2 - wd ** 2)


def detuned_ok(peak, bound):
    """The constant 2 is sharp: peak meets the bound, it is not merely under a looser one."""
    return peak <= bound * (1 + 1e-6) and abs(peak - bound) / bound < 1e-4


def damped_radius(force, gam, w0):
    return force / (gam * w0)


def pump_gain(eps):
    return pi * eps / 2


def pump_threshold(gam, w0):
    return 2.0 * gam / w0


def l3_closed(g, c, w):
    if g == 1.0:
        return 1.0 + c * w
    return g ** w + c * (g ** w - 1) / (g - 1)


def l3_fit_ok(fits):
    """fits is (window, fraction of span, relative error, fitted ln g), windows increasing.
    The coded mixture is not L3: the residual is a positive shrinking fraction of the
    span, the relative gap stays large, and the fitted ln g rises with the window.
    Fractions are pinned to the 0.35/0.65 mixture so a shifted mixture fails."""
    if [f[0] for f in fits] != [5, 25, 100]:
        return False
    frac = [f[1] for f in fits]
    rel = [f[2] for f in fits]
    lg = [f[3] for f in fits]
    pinned = (0.036, 0.018, 0.010)
    return (
        frac[0] > frac[1] > frac[2] > 0
        and lg[0] < lg[1] < lg[2]
        and all(r > 0.20 for r in rel)
        and all(abs(frac[i] - pinned[i]) < 0.004 for i in range(3))
    )


def circle_map_ok(coupling, detuning, half_width):
    """half_width has to be K/(2 pi), and the drive has to sit inside it."""
    drive_max = max(abs(d) for d in detuning) / (2 * pi)
    return (
        close_to(coupling, 0.16, 1e-12)
        and close_to(half_width, coupling / (2 * pi), 1e-12)
        and drive_max < half_width
        and drive_max <= 0.008 + 1e-4
    )


def hover_ok(ratio0, late_frac, fast99, alias):
    """The stated hover. From position 15 the ratio is 0.903% off 2, which the
    one-decimal statement "0.9%" rounds; the predicate keeps the measured figure.
    Fast step 1.912 rad at position 99; the undriven step hits pi at position 173."""
    return (
        close_to(ratio0, 2.620, 0.002)
        and late_frac < 0.0091
        and close_to(fast99, 1.912, 0.003)
        and fast99 < pi
        and alias == 173
    )


def alias_position():
    return next(p for p in range(1000) if 0.19 + 0.017 * (p + 1) >= pi)


def d2_ok(retention, stages):
    """The product is 0.1967 and that many stages actually produce a 1e7 ratio.
    A sign error in the stage count fails the power check."""
    return (
        close_to(retention, 0.19673, 1e-4)
        and stages > 0
        and abs(retention ** stages - 1e-7) / 1e-7 < 1e-6
    )


def e3_ok(values):
    """The three named constants, not merely any three distinct numbers."""
    named = (pi / 8, 1 / pi, 2 / pi)
    return (
        len(values) == 3
        and all(close_to(a, b, 1e-12) for a, b in zip(values, named))
        and len({round(v, 6) for v in values}) == 3
    )


def a1_ok(weights):
    """Every offset the report names, not only the first exception and two samples."""
    if any(weights[k] != 0.382 for k in range(1, 233)):
        return False
    return (
        weights[233] == 0.618
        and weights[377] == 0.618
        and weights[610] == 1.0
        and weights[987] == 1.0
        and weights[1597] == 1.0
    )


def a2_ok(largest_step, alias):
    return largest_step < pi and alias == 173


def t2_ok(amp, rotations, eta):
    """amp equals the turn count, and the rapidity then collapses to 0.22 + 0.66 w."""
    return close_to(amp, rotations, 1e-12) and close_to(eta, 0.22 + 0.66 * rotations, 1e-12)


# ---------------------------------------------------------------- K: kernel
def coeffs(n):
    """Harmonic coefficients c_0..c_n of (1+cos d)^n = c_0 + sum_m c_m cos(m d)."""
    c = [comb(2 * n, n) / 2 ** n]
    c += [2 * comb(2 * n, n - m) / 2 ** n for m in range(1, n + 1)]
    return c


def k_direct(n, d):
    return (1.0 + cos(d)) ** n


def k_harm(n, d):
    c = coeffs(n)
    return sum(c[m] * cos(m * d) for m in range(n + 1))


def check_k1():
    worst = 0.0
    for n in range(1, 33):
        # exact integer statement at d = 0: C(2n,n) + 2 sum C(2n,n-m) = 4^n
        assert comb(2 * n, n) + 2 * sum(comb(2 * n, n - m) for m in range(1, n + 1)) == 4 ** n
        for i in range(2001):
            d = -pi + 2 * pi * i / 2000
            a, b = k_direct(n, d), k_harm(n, d)
            worst = max(worst, abs(a - b) / 2 ** n)
    report("K1 harmonic identity, n=1..32", worst < 1e-12,
           f"max |direct-harmonic| / 2^n = {worst:.2e} (proof: 0); integer sum = 4^n exact")
    report("K1 coefficients positive", all(x > 0 for n in range(1, 33) for x in coeffs(n)),
           "every c_m > 0 for n=1..32 (proof: binomials)")


def check_k2():
    # the kernel in the owner's code: 3/2 + rho (2 cos d + 1/2 cos 2d); proof: min = (3/2)(1-rho) at d = pi
    ok = True
    rows = []
    for rho in (0.5, 1.0, 1.5, 2.0, 4.0):
        m = min(1.5 + rho * (2 * cos(d) + 0.5 * cos(2 * d))
                for d in (-pi + 2 * pi * i / 20000 for i in range(20001)))
        pred = 1.5 * (1 - rho)
        ok &= abs(m - pred) < 1e-6
        rows.append(f"rho={rho}: {m:+.4f} (pred {pred:+.4f})")
    report("K2 minimum of the coded rank-5 kernel", ok, "; ".join(rows))


def phi_map(n, theta):
    c = coeffs(n)
    f = [sqrt(c[0])]
    for m in range(1, n + 1):
        f += [sqrt(c[m]) * cos(m * theta), sqrt(c[m]) * sin(m * theta)]
    return f


def check_k3_k4():
    rng = random.Random(20261214)
    eps = 1e-3
    worst_state = 0.0
    worst_prefix = 0.0
    min_margin = float("inf")
    hull_ok = True
    for n in (1, 2, 4, 8):
        for trial in range(50):
            T = 64
            th = [rng.uniform(-pi, pi) for _ in range(T)]
            # adversarial: half the trials put every key at phase reversal of the last query
            if trial % 2:
                th = [th[-1] + pi + rng.uniform(-0.05, 0.05) for _ in range(T - 1)] + [th[-1]]
            w = [rng.uniform(0.0, 4.0) for _ in range(T)]
            v = [rng.uniform(-3.0, 3.0) for _ in range(T)]
            F = 2 * n + 1
            sz = [0.0] * F  # normaliser accumulators
            sv = [0.0] * F  # value accumulators
            s0 = 0.0        # sum of weights (isotropic floor)
            s0v = 0.0
            outs = []
            for t in range(T):
                f = phi_map(n, th[t])
                for i in range(F):
                    sz[i] += w[t] * f[i]
                    sv[i] += w[t] * f[i] * v[t]
                s0 += w[t]
                s0v += w[t] * v[t]
                q = phi_map(n, th[t])
                Z = eps * s0 + sum(q[i] * sz[i] for i in range(F))
                N = eps * s0v + sum(q[i] * sv[i] for i in range(F))
                # direct O(t) sum over the prefix
                Zd = sum(w[j] * (eps + k_direct(n, th[t] - th[j])) for j in range(t + 1))
                Nd = sum(w[j] * (eps + k_direct(n, th[t] - th[j])) * v[j] for j in range(t + 1))
                worst_state = max(worst_state, abs(Z - Zd) / max(Zd, 1e-300), abs(N - Nd) / max(abs(Nd), 1.0))
                if s0 > 0:
                    min_margin = min(min_margin, Z / (eps * s0))
                    out = N / Z
                    lo, hi = min(v[: t + 1]), max(v[: t + 1])
                    hull_ok &= lo - 1e-9 <= out <= hi + 1e-9
                    outs.append(out)
            # prefix causality: recompute the first half alone
            sz = [0.0] * F; sv = [0.0] * F; s0 = 0.0; s0v = 0.0
            for t in range(T // 2):
                f = phi_map(n, th[t])
                for i in range(F):
                    sz[i] += w[t] * f[i]; sv[i] += w[t] * f[i] * v[t]
                s0 += w[t]; s0v += w[t] * v[t]
                Z = eps * s0 + sum(f[i] * sz[i] for i in range(F))
                N = eps * s0v + sum(f[i] * sv[i] for i in range(F))
                if s0 > 0:
                    worst_prefix = max(worst_prefix, abs(N / Z - outs[t]))
    report("K3 normaliser >= eps * sum(w)", min_margin >= 1.0 - 1e-9,
           f"min Z / (eps sum w) = {min_margin:.6f} over 200 sequences incl. phase reversal (proof: >= 1)")
    report("K3 readout inside the hull of the values", hull_ok, "every output within [min v, max v] of its prefix")
    report("K4 fixed state equals the direct sum", worst_state < 1e-9,
           f"max relative difference = {worst_state:.2e}; state = 2(2n+1)+2 numbers per pair, any length")
    report("K4 prefix causality", worst_prefix == 0.0,
           f"output at t from the prefix alone differs by {worst_prefix:.1e} (proof: identical)")


def check_k5():
    ok = True
    rows = []
    for n in (1, 2, 4, 8, 16, 32):
        pred = 2 * math.acos(2 ** (-1 / (2 * n)))
        lo, hi = 0.0, pi
        for _ in range(80):
            mid = (lo + hi) / 2
            if k_direct(n, mid) > 2 ** (n - 1):
                lo = mid
            else:
                hi = mid
        ok &= abs(lo - pred) < 1e-9
        rows.append(f"n={n}: {math.degrees(pred):.1f} deg")
    report("K5 half-height width 2 acos(2^(-1/2n))", ok, ", ".join(rows))


def check_k6():
    # ((1+cos d)/2)^n <= exp(-(n/2)(1-cos d)), and >= that times exp(-n x^2), x=(1-cos d)/2 <= 1/2
    ok = True
    for n in (1, 2, 4, 8, 16, 32, 64):
        for i in range(1, 2000):
            d = pi * i / 2000
            x = (1 - cos(d)) / 2
            lhs = (1 - x) ** n
            up = exp(-n * x)
            low = exp(-n * x - n * x * x)
            ok &= k6_point_ok(lhs, up, low, x)
    report("K6 sandwich by the von Mises (softmax on the circle) kernel", ok,
           "e^{-n x - n x^2} <= ((1+cos d)/2)^n <= e^{-n x}, x=(1-cos d)/2; inverse temperature n/2")


# -------------------------------------------------------------- L: the lift
def rk4(f, y, t, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, [y[i] + h / 2 * k1[i] for i in range(len(y))])
    k3 = f(t + h / 2, [y[i] + h / 2 * k2[i] for i in range(len(y))])
    k4 = f(t + h, [y[i] + h * k3[i] for i in range(len(y))])
    return [y[i] + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(len(y))]


def integrate(f, y, t0, t1, steps):
    h = (t1 - t0) / steps
    t = t0
    for _ in range(steps):
        y = rk4(f, y, t, h)
        t += h
    return y


def check_l1():
    F = 0.1
    # w0 = 1 keeps the printed lift; w0 = 2 makes /w0**2 distinct from /w0 and from F/(gamma).
    worst = 0.0
    lifts_note = ""
    for w0 in (1.0, 2.0):
        f = lambda t, y, w0=w0: [y[1], -w0 * w0 * y[0] + F * cos(w0 * t)]
        y = [0.0, 0.0]
        T = 2 * pi / w0
        radii = []
        for k in range(1, 21):
            y = integrate(f, y, (k - 1) * T, k * T, 4000)
            r = math.hypot(y[0], y[1] / w0)
            radii.append(r)
            worst = max(worst, abs(r - resonant_radius(k, F, w0)))
        if w0 == 1.0:
            lifts = [radii[i + 1] - radii[i] for i in range(19)]
            lifts_note = f"lift per turn {min(lifts):.6f}..{max(lifts):.6f} (pred {pi*F:.6f}, constant)"
    report("L1 resonant drive: radius after k turns = pi k F / w0^2", worst < 1e-8,
           f"max error {worst:.1e}; {lifts_note}; checked at w0 = 1 and w0 = 2")
    # detuned drive: bounded, no net lift. The factor 2 is sharp (peak meets the bound).
    w0, wd = 1.0, 1.1
    g = lambda t, y: [y[1], -w0 * w0 * y[0] + F * cos(wd * t)]
    y = [0.0, 0.0]
    T = 2 * pi / w0
    peak = 0.0
    for k in range(1, 201):
        y = integrate(g, y, (k - 1) * T, k * T, 400)
        peak = max(peak, abs(y[0]))
    bound = detuned_bound(F, w0, wd)
    report("L1 detuned drive stays bounded (no lift)", detuned_ok(peak, bound),
           f"peak |x| over 200 turns = {peak:.4f} <= 2F/|w0^2-w^2| = {bound:.4f}")
    # damped resonant drive saturates: constant radius. w0 = 2 separates F/(gamma w0) from F/gamma.
    gam = 0.05
    damp_ok = True
    damp_rows = []
    for w0 in (1.0, 2.0):
        h = lambda t, y, w0=w0: [y[1], -w0 * w0 * y[0] - gam * y[1] + F * cos(w0 * t)]
        y = [0.0, 0.0]
        T = 2 * pi / w0
        rr = []
        for k in range(1, 401):
            y = integrate(h, y, (k - 1) * T, k * T, 400)
            rr.append(math.hypot(y[0], y[1] / w0))
        pred = damped_radius(F, gam, w0)
        damp_ok &= abs(rr[-1] - pred) / pred < 1e-3
        damp_rows.append((w0, rr[-1], pred, rr[-1] - rr[-2]))
    w1 = damp_rows[0]
    report("L1 damped resonance saturates at F/(gamma w0)", damp_ok,
           f"radius after 400 turns {w1[1]:.5f} (pred {w1[2]:.5f}); last-turn lift {w1[3]:.1e}: a constant-radius orbit; "
           f"w0=2 radius {damp_rows[1][1]:.5f} (pred {damp_rows[1][2]:.5f})")


def check_l2():
    # octave pump: x'' + w0^2 (1 + e cos 2 w0 t) x = 0. Proof to first order: log-amplitude gain per
    # turn of the fundamental = pi e / 2. Measured from the monodromy matrix over one turn.
    w0 = 1.0
    rows = []
    ok = True
    for e in (0.02, 0.05, 0.1):
        f = lambda t, y: [y[1], -w0 * w0 * (1 + e * cos(2 * w0 * t)) * y[0]]
        T = 2 * pi / w0
        a = integrate(f, [1.0, 0.0], 0.0, T, 20000)
        b = integrate(f, [0.0, 1.0], 0.0, T, 20000)
        tr = a[0] + b[1]
        det = a[0] * b[1] - a[1] * b[0]
        lam = (abs(tr) + sqrt(tr * tr - 4 * det)) / 2
        gain = log(lam)
        pred = pump_gain(e)
        ok &= abs(gain - pred) / pred < 2 * e and abs(det - 1) < 1e-8
        rows.append(f"e={e}: {gain:.5f} (pred {pred:.5f})")
    report("L2 octave (2:1) pump: rapidity lift per turn = pi e / 2", ok,
           "; ".join(rows) + "; det = 1 (area kept)")
    # with loss gamma the pump lifts only above threshold e > 2 gamma / w0.
    # The probes are 0.8 and 1.2 times that threshold, and the threshold itself is pinned
    # at 0.10, so a shifted formula (gamma/w0, or 0.15) fails even when 0.08 and 0.12
    # would have sat on the same sides of the true threshold.
    gam, w0 = 0.05, 1.0
    thr = pump_threshold(gam, w0)
    out = []
    ok = close_to(thr, 0.10, 1e-12)
    for e, expect in ((0.8 * thr, False), (1.2 * thr, True)):
        f = lambda t, y, e=e: [y[1], -gam * y[1] - w0 * w0 * (1 + e * cos(2 * w0 * t)) * y[0]]
        T = 2 * pi / w0
        a = integrate(f, [1.0, 0.0], 0.0, T, 20000)
        b = integrate(f, [0.0, 1.0], 0.0, T, 20000)
        tr = a[0] + b[1]
        det = a[0] * b[1] - a[1] * b[0]
        disc = tr * tr - 4 * det
        lam = (abs(tr) + sqrt(disc)) / 2 if disc >= 0 else sqrt(det)
        ok &= (lam > 1) == expect
        out.append(f"e={e:.2f}: multiplier {lam:.4f}")
    report("L2 threshold e = 2 gamma / w0 (= 0.10 here)", ok, "; ".join(out))


def check_l3():
    # per-turn recurrence a_{w+1} = g a_w + c, a_0 = 1; rapidity u = ln a.
    ok = True
    for g, c in ((1.0, 0.3), (1.05, 0.0), (1.05, 0.3), (0.9, 0.3)):
        a = 1.0
        for w in range(1, 200):
            a = g * a + c
            closed = l3_closed(g, c, w)
            ok &= abs(a - closed) / closed < 1e-10
    report("L3 closed form of a_{w+1} = g a_w + c", ok,
           "g=1: u = ln(1+cw) (log law); c=0: u = w ln g (linear law); g<1: a -> c/(1-g) (constant radius)")
    # how far is the derived two-parameter law from the coded 0.35 w + 0.65 ln(1+w)? A fit residual,
    # reported per window. It is not a tolerance and no pass criterion hangs on it.
    span = 0.12
    target = lambda w: span * (0.35 * w + 0.65 * math.log1p(w))
    derived = lambda w, lg, c: log(exp(lg * w) + c * (math.expm1(lg * w) / lg))
    rows = []
    fits = []
    for W in (5, 25, 100):
        ws = [W * k / 100 for k in range(101)]
        best = (1e9, 0, 0)
        for i in range(1, 300):
            lg = 0.0002 * i
            for j in range(1, 300):
                c = 0.0005 * j
                err = max(abs(derived(w, lg, c) - target(w)) for w in ws)
                if err < best[0]:
                    best = (err, lg, c)
        err, lg, c = best
        rel = max(abs(derived(w, lg, c) - target(w)) / target(w) for w in ws[1:])
        frac = err / target(W)
        fits.append((W, frac, rel, lg))
        rows.append(f"{W} turns: max |du| {err:.4f} ({100*frac:.1f}% of span), "
                    f"max relative {100*rel:.0f}%, ln g {lg:.4f}, c {c:.4f}")
    report("L3 derived law against the coded mixture (fit residual, reported only)", l3_fit_ok(fits), "; ".join(rows))


def check_l6():
    # early warning: for a' = G a + c the lifts d_w = a_{w+1} - a_w satisfy d_{w+1} = G d_w exactly,
    # so two consecutive lifts give G and the plateau a_w + d_w / (1 - G) before the radius is flat.
    ok = True
    rows = []
    for G, c in ((0.9, 0.3), (0.97, 0.1), (0.8, 1.0)):
        a = [1.0]
        for _ in range(400):
            a.append(affine(a[-1], G, c))
        d = [a[i + 1] - a[i] for i in range(400)]
        G_est = d[4] / d[3]
        plateau_est = a[4] + d[4] / (1 - G_est)
        plateau = c / (1 - G)
        # first turn at which the radius is within 1% of the plateau
        flat = next((i for i in range(400) if abs(a[i] - plateau) <= 0.01 * plateau), None)
        ok &= flat is not None and abs(G_est - G) < 1e-9 and abs(plateau_est - plateau) < 1e-6
        rows.append(f"G={G}: from turns 3-5, G_est {G_est:.4f}, plateau {plateau_est:.4f} (true {plateau:.4f}), "
                    f"radius within 1% only at turn {flat}")
    report("L6 the ratio of consecutive lifts gives the collapse ahead of time", ok, "; ".join(rows))
    # and for a healthy spiral (G >= 1) the same ratio is >= 1
    a = [1.0]
    for _ in range(50):
        a.append(affine(a[-1], 1.03, 0.1))
    r = [(a[i + 2] - a[i + 1]) / (a[i + 1] - a[i]) for i in range(48)]
    report("L6 a sustained spiral has lift ratio >= 1", min(r) >= 1.0 - 1e-12, f"ratio {min(r):.4f}..{max(r):.4f} at G = 1.03")


# ------------------------------------------------------- W: winding and lock
def tppe_run():
    cfg = dict(start=0.05, span=0.12, wf=0.19, ws=0.07, kf=0.08, ks=0.04)
    tf = ts = 0.0
    rows = []
    for p in range(100):
        psi = tf - 2 * ts
        df, ds = (p + 1) * 0.017, (p + 1) * 0.009
        nf = tf + df + cfg["wf"] - cfg["kf"] * sin(psi)
        ns = ts + ds + cfg["ws"] + cfg["ks"] * sin(psi)
        w = (nf + ns) / (2 * pi)
        u = cfg["start"] + cfg["span"] * (0.35 * w + 0.65 * math.log1p(w))
        rows.append((p, nf - tf, ns - ts, nf - 2 * ns, w, u, tanh(u / 2)))
        tf, ts = nf, ns
    return rows


def check_w1():
    rows = tppe_run()
    psis = [r[3] for r in rows]
    ratios = [r[1] / r[2] for r in rows[10:]]
    us = [r[5] for r in rows]
    w_end, u_end, rho_end = rows[-1][4], rows[-1][5], rows[-1][6]
    strict = all(us[i + 1] > us[i] for i in range(99))
    # Adler condition for psi' = psi + D_p - K sin psi : locked while |D_p| < K
    K = 0.08 + 2 * 0.04
    D = [0.19 - 2 * 0.07 + (p + 1) * (0.017 - 2 * 0.009) for p in range(100)]
    locked = all(abs(d) < K for d in D)
    report("W1 TPPE recurrence with the pinned constants", strict,
           f"after 100 positions: w = {w_end:.3f} turns, u = {u_end:.4f}, rho = {rho_end:.4f}; radius strictly increasing")
    report("W1 TPPE phases are locked 2:1 for the whole epoch", locked and max(abs(x) for x in psis) < pi / 2,
           f"detuning D in [{min(D):+.3f}, {max(D):+.3f}], K = {K:.2f}, |D| < K throughout; "
           f"psi stays in [{min(psis):+.3f}, {max(psis):+.3f}] rad; step ratio fast/slow {min(ratios):.3f}..{max(ratios):.3f}")
    half = K / (2 * pi)
    report("W1 the same map as a circle map", circle_map_ok(K, D, half),
           f"coupling K = {K:.2f}; drive D/2pi in [{min(D)/(2*pi):+.4f}, {max(D)/(2*pi):+.4f}], "
           f"lock range half-width K/2pi = {half:.4f}")
    all_ratios = [r[1] / r[2] for r in rows]
    late = [abs(x - 2) / 2 for x in all_ratios[15:]]
    alias = alias_position()
    report("W1 the ratio hovers about 2:1 and the phase samples coarsely",
           hover_ok(all_ratios[0], max(late), rows[-1][1], alias),
           f"ratio {all_ratios[0]:.3f} at position 0, within {100*max(late):.2f}% of 2 from position 15; "
           f"fast step at position 99 = {rows[-1][1]:.3f} rad ({math.degrees(rows[-1][1]):.0f} deg); "
           f"undriven fast step reaches pi at position {alias}")
    # W4: with a rising radius no two positions coincide, whatever the ratio
    pts = [(round(r[1], 12), r[5]) for r in rows]
    us_ = [r[5] for r in rows]
    report("W4 a rising radius keeps every position distinct at a locked ratio", len(set(us_)) == len(us_),
           f"{len(set(us_))} distinct radii over {len(us_)} positions (proof: u strictly increasing)")


def gaps(alpha, N):
    pts = sorted((k * alpha) % 1.0 for k in range(N))
    g = [pts[i + 1] - pts[i] for i in range(N - 1)] + [1.0 - pts[-1] + pts[0]]
    return g


def check_w2():
    phi = (1 + sqrt(5)) / 2
    worst_ratio = 0.0
    max_kinds = 0
    for N in range(2, 1500):
        g = gaps(1 / phi, N)
        kinds = sorted(set(round(x, 9) for x in g))
        max_kinds = max(max_kinds, len(kinds))
        worst_ratio = max(worst_ratio, max(g) / min(g))
    report("W2 golden rotation: at most 3 gap sizes, largest/smallest bounded", max_kinds <= 3 and worst_ratio < phi ** 2 + 1e-6,
           f"N = 2..1499: gap kinds <= {max_kinds}, max ratio {worst_ratio:.4f} (proof: <= phi^2 = {phi**2:.4f})")
    g = gaps(0.5, 64)
    report("W2 a 2:1 rotation closes", len(set(round((k * half_turn()) % 1.0, 12) for k in range(64))) == 2,
           "64 steps of rotation number 1/2 visit 2 distinct points")
    # Hurwitz: liminf over q of q^2 |alpha - p/q| is 1/sqrt(5) for phi, the largest possible.
    # The limit is a tail statement (q = 1 gives 0.382 for phi), so small q are left out.
    hv = {"phi": tail_best(phi, 5000), "sqrt2": tail_best(sqrt(2), 5000), "e": tail_best(math.e, 5000), "pi": tail_best(pi, 5000)}
    report("W2 golden ratio is the hardest to approximate by fractions", abs(hv["phi"] - 1 / sqrt(5)) < 1e-3 and hv["phi"] == max(hv.values()),
           "min q^2|a-p/q|, 100<=q<5000: " + ", ".join(f"{k} {v:.4f}" for k, v in hv.items()) + f" (proof: phi -> 1/sqrt5 = {1/sqrt(5):.4f})")


def check_g():
    # geometry: upper sheet, Poincare radius, turn length, staircase
    ok = True
    for u in (0.05, 0.5, 1.3553, 5.0, 11.5):
        ok &= abs(math.cosh(u) ** 2 - math.sinh(u) ** 2 - 1) < 1e-6 * math.cosh(u) ** 2
        ok &= abs(math.sinh(u) / (1 + math.cosh(u)) - tanh(u / 2)) < 1e-12
    report("G1 upper sheet and Poincare radius", ok, "cosh^2 - sinh^2 = 1; sinh u / (1 + cosh u) = tanh(u/2)")
    # runtime staircase: radius_for_rotations(floor(w)) is flat inside every turn
    rad = lambda w: 1.0 + 0.9 * (0.35 * w + 0.65 * math.log1p(w))
    flat = sum(1 for i in range(1, 400) if rad(math.floor(i * 0.05)) == rad(math.floor((i - 1) * 0.05)))
    report("G2 the floor() in the runtime makes a staircase", flat == 380,
           f"{flat} of 399 steps at 0.05 turn per step have zero lift (constant radius inside each turn)")


# ------------------------- D and M: two owner papers read on 2026-12-14
def check_d():
    # "The Geometry of Disregard" (Drive, v4) and Meta-Superposition (2026-11-04)
    phi = (1 + sqrt(5)) / 2
    near = lambda x: abs(x - round(x))
    # D1: the paper writes delta = inf over n >= 1 of n*||n w||. For phi that infimum
    # is taken at n = 1 and is 2 - phi; 1/sqrt(5) is the limit of the tail, not the infimum.
    vals = [(n * near(n * phi), n) for n in range(1, 5000)]
    inf_all, at = min(vals)
    tail = min(v for v, n in vals if n >= 100)
    report("D1 Hurwitz constant is a tail limit, not an infimum over n >= 1",
           abs(inf_all - (2 - phi)) < 1e-12 and at == 1 and abs(tail - 1 / sqrt(5)) < 1e-3,
           f"inf over n>=1 of n*||n phi|| = {inf_all:.4f} at n = {at} (2 - phi = {2 - phi:.4f}); "
           f"min over 100<=n<5000 = {tail:.4f} (1/sqrt5 = {1 / sqrt(5):.4f})")
    # D2: per-stage retention (1/phi)(1/pi) and the number of stages a 1e7 ratio would need
    r = 1 / (phi * pi)
    n7 = log(1e7) / -log(r)
    report("D2 retention product and the stages needed for a 1e7 ratio", d2_ok(r, n7),
           f"(1/phi)(1/pi) = {r:.4f}; r^n = 1e-7 needs n = {n7:.2f} stages (the paper fixes no n)")
    # D3: phi^(-d/tau) with a learned tau is plain exponential decay with tau' = tau/ln(phi)
    err = max(abs(phi ** (-d / t) - exp(-d / (t / log(phi)))) for d in range(0, 200) for t in (0.5, 3.0, 40.0))
    report("D3 phi-decay with a learned timescale is exponential decay", err < 1e-12,
           f"max |phi^(-d/tau) - exp(-d ln(phi)/tau)| = {err:.1e}; the base is absorbed by tau")
    # D4: the TPPE step commutes with the shift (2c, c), which leaves psi fixed, and with no other
    def step(tf, ts, p):
        psi = tf - 2 * ts
        return (tf + (p + 1) * 0.017 + 0.19 - 0.08 * sin(psi), ts + (p + 1) * 0.009 + 0.07 + 0.04 * sin(psi))
    worst_diag = worst_other = 0.0
    rng = random.Random(20261214)
    for _ in range(2000):
        tf, ts, c, p = rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3), rng.randrange(100)
        a = step(tf, ts, p)
        b = step(tf + 2 * c, ts + c, p)
        worst_diag = max(worst_diag, abs(b[0] - a[0] - 2 * c), abs(b[1] - a[1] - c))
        e = step(tf + c, ts, p)
        worst_other = max(worst_other, abs(e[0] - a[0] - c), abs(e[1] - a[1]))
    report("D4 TPPE is translation-equivariant along the locked direction only",
           worst_diag < 1e-12 and worst_other > 0.05,
           f"shift (2c, c): max defect {worst_diag:.1e}; shift (c, 0): max defect {worst_other:.3f} "
           f"(the paper's lemma needs every shift; the coupling keeps one)")
    # M1: confidence update c' = c + (1-c) q on success, c (1-q) on failure is a' = G a + k
    # with G = 1 - q < 1: fixed point p (the success rate), variance q p (1-p) / (2-q)
    q, p0 = 0.1, 1320 / 1368
    rng = random.Random(20261214)
    c, acc, acc2, n = 0.5, 0.0, 0.0, 0
    for i in range(400000):
        c = c + (1 - c) * q if draw_success(rng, p0) else c * (1 - q)
        if i >= 1000:
            acc += c; acc2 += c * c; n += 1
    mean = acc / n
    sd = sqrt(acc2 / n - mean * mean)
    sd_pred = sqrt(q * p0 * (1 - p0) / (2 - q))
    report("M1 the confidence update is the saturating regime of the one law (G = 0.9)",
           abs(mean - p0) < 2e-3 and abs(sd - sd_pred) < 2e-3 and abs((0.6 + 0.4 * q) - 0.64) < 1e-12,
           f"long-run mean {mean:.4f} (proof: success rate {p0:.4f}); sd {sd:.4f} (proof {sd_pred:.4f}); "
           f"half-life {log(2) / -log(1 - q):.2f} outcomes; 0.6 -> 0.64 after one success")


# ---------------- E and A: the first source and the two implementations
def check_e():
    # "Emergence Without Assumption" (Drive), tit.py and atlas_transformer.py (HNPA repo),
    # and the Atlas paper (Elle docs/atlas.tex). Read on 2026-12-14.
    phi = (1 + sqrt(5)) / 2
    near = lambda x: abs(x - round(x))
    # E1: the paper's recurrence constant is delta = inf over n >= 1 of n*||n a||.
    # Search for its maximiser on (0, 1/2] with no use of phi in the search.
    M, best_d, best_a = 1000000, 0.0, 0.0
    for i in range(1, M // 2 + 1):
        a = i / M
        d = 1e9
        for n in range(1, 90):
            v = n * near(n * a)
            if v < d:
                d = v
                if d <= best_d:
                    break
        if d > best_d:
            best_d, best_a = d, a
    report("E1 the infimum form is maximised at the golden class, with value 1/phi^2",
           abs(best_a - (2 - phi)) < 2e-5 and abs(best_d - 1 / phi ** 2) < 2e-5,
           f"grid of 1e-6 on (0, 1/2], n < 90, phi not used: argmax {best_a:.6f}, value {best_d:.6f} "
           f"(2 - phi = 1/phi^2 = {2 - phi:.6f}; the paper states 1/sqrt5 = {1 / sqrt(5):.6f})")
    # E2: every irrational rotation equidistributes (Weyl); none keeps a density elevation,
    # and the golden rotation has near-returns too (||F_k phi|| -> 0)
    def disc(a, N):
        pts = sorted((k * a) % 1.0 for k in range(1, N + 1))
        return max(max(abs((i + 1) / N - x), abs(i / N - x)) for i, x in enumerate(pts))
    ds = {nm: disc(a, 100000) for nm, a in (("phi", phi - 1), ("sqrt2", sqrt(2) - 1), ("e", math.e - 2))}
    fk = near(832040 * phi)
    report("E2 no irrational winding keeps a permanent density elevation", max(ds.values()) < 1e-4 and fk < 1e-6,
           "discrepancy at N = 100000: " + ", ".join(f"{k} {v:.1e}" for k, v in ds.items())
           + f"; golden near-return ||F_30 phi|| = {fk:.1e}")
    # E3: three different suppression constants across the sources
    c = (pi / 8, 1 / pi, 2 / pi)
    report("E3 the suppression constant differs between the sources", e3_ok(c),
           f"pi/8 = {c[0]:.4f} (Emergence, Prop. 6.6); 1/pi = {c[1]:.4f} (Disregard, both READMEs); 2/pi = {c[2]:.4f} (cited bias)")
    # A1: atlas_transformer.py three-gap mask: weight by circular distance of (k*phi mod 1)
    w = {}
    for k in range(1, 4096):
        d = near(k * (phi - 1))
        w[k] = 1.0 if d < 0.001 else (0.618 if d < 0.002 else 0.382)
    report("A1 the three-gap mask is constant below offset 233", a1_ok(w),
           f"offsets 1..232 all weigh 0.382; 233 and 377 weigh 0.618; 610, 987, 1597 weigh 1.0; "
           f"the diagonal is set to 0, so a token's weight on itself is removed")
    # A2: Atlas paper, sampling lemma: winding is recoverable while every step is < pi
    rows = tppe_run()
    mx = max(r[1] for r in rows)
    alias = alias_position()
    report("A2 TPPE meets the Atlas paper's sampling gate for 100 positions", a2_ok(mx, alias),
           f"largest fast step {mx:.3f} rad < pi; margin {pi - mx:.3f}; tolerated disturbance per position {(pi - mx) / 2:.3f} rad; "
           f"the gate fails at position {alias} (W5)")


def check_t():
    # MetaHackathon ablation_benchmarks/cuda_rust/src/toroidal.rs @ 3a2ceca, TPE section of
    # 2026-10-31: coupling is sin(theta_s - theta_f), which pulls the two phases to ONE speed.
    wf, ws, kf, ks = 0.1, 0.05, 0.3, 0.15
    tf = ts = 0.0
    steps = []
    for _ in range(400):
        nf = tf + wf + kf * sin(ts - tf)
        ns = ts + ws + ks * sin(tf - ts)
        steps.append((nf - tf, ns - ts))
        tf, ts = nf, ns
    f, s_ = steps[-1]
    common = (ks * wf + kf * ws) / (kf + ks)
    report("T1 the 2026-10-31 TPE step locks 1:1, not 2:1",
           abs(f - s_) < 1e-9 and abs(f - common) < 1e-9 and abs(wf - ws) < kf + ks,
           f"after 400 steps fast and slow both advance {f:.5f} rad (proof: (ks wf + kf ws)/(kf + ks) = {common:.5f}); "
           f"ratio {f / s_:.4f}; psi = theta_f - 2 theta_s drifts {-s_:+.5f} rad per step")
    # the only caller passes drive_mod = 0, so amplitude equals rotations and adds no information
    amp = w = 0.0
    for _ in range(100):
        amp = max(amp + 0.05 + 0.0, 0.0)
        w = max(w + 0.05, 0.0)
    eta = 0.22 + 0.38 * w + 0.28 * amp
    report("T2 with drive_mod = 0 the amplitude is the turn count", t2_ok(amp, w, eta),
           f"amp = {amp:.3f}, rotations = {w:.3f}; rapidity 0.22 + 0.38 w + 0.28 amp reduces to 0.22 + 0.66 w")


def check_f():
    # 3.7.4: what a driven dissipative system requires of the clock and the radius
    K, sig, N = 0.16, 0.05, 400000
    rng = random.Random(20261214)
    # F1: a coupled (contracting) clock holds its phase under disturbance:
    # psi' = psi + D - K sin psi + xi  has stationary sd  sig / sqrt(1 - r^2),  r = 1 - sqrt(K^2 - D^2)
    out = []
    for D in (0.0, 0.05):
        r = 1 - sqrt(K * K - D * D)
        psi = math.asin(D / K)
        m = m2 = 0.0
        for i in range(N):
            psi = psi + D - K * sin(psi) + rng.gauss(0.0, sig)
            m += psi; m2 += psi * psi
        sd = sqrt(m2 / N - (m / N) ** 2)
        out.append((D, r, sd, sig / sqrt(1 - r * r)))
    ok = all(abs(sd - pred) / pred < 0.03 for _, _, sd, pred in out)
    report("F1 a contracting clock holds: hover width = disturbance / sqrt(1 - r^2)", ok,
           "; ".join(f"D = {D:.2f}: r = {r:.3f}, sd {sd:.4f} (proof {pred:.4f}, {pred / sig:.2f} x the disturbance)" for D, r, sd, pred in out))
    # F2: the uncoupled constant step (K = 0) does not hold: the same disturbance accumulates without bound
    psi, marks = 0.0, {}
    rng = random.Random(20261214)
    for i in range(1, 40001):
        psi += rng.gauss(0.0, sig)
        if i in (100, 10000, 40000):
            marks[i] = psi
    # variance across 400 independent runs at two horizons
    def spread(T):
        rr = random.Random(7)
        v = []
        for _ in range(400):
            x = 0.0
            for _ in range(T):
                x += rr.gauss(0.0, sig)
            v.append(x)
        mu = sum(v) / len(v)
        return sqrt(sum((x - mu) ** 2 for x in v) / len(v))
    s100, s1600 = spread(100), spread(1600)
    report("F2 an uncoupled constant step cannot hold: phase error grows as sqrt(steps)",
           abs(s100 - sig * 10) / (sig * 10) < 0.12 and abs(s1600 - sig * 40) / (sig * 40) < 0.12,
           f"sd after 100 steps {s100:.3f} (proof {sig * 10:.3f}), after 1600 steps {s1600:.3f} (proof {sig * 40:.3f}); no stationary width exists")
    # F3: energy balance a' = (1 - rho) g a + c. With nothing retired (g = 1) the amplitude cannot be held
    # above c / rho, whatever it started at; sustained lift needs g (1 - rho) >= 1 on every turn.
    rho, c = 0.1, 0.02
    a = 5.0
    for _ in range(400):
        a = unfed(a, rho, c)
    g_min = 1 / (1 - rho)
    report("F3 with no surprise retired the lift is lost; holding it needs gain >= 1/(1 - rho)",
           abs(a - c / rho) < 1e-9,
           f"start 5.0, rho = {rho}, c = {c}: after 400 turns a = {a:.6f} (proof c/rho = {c / rho:.6f}); "
           f"break-even gain per turn {g_min:.4f}, i.e. {log(g_min):.4f} nats retired per turn net of cost")


def check_h():
    # 3.7.4 F-9: if the two harmonics of the n = 2 kernel are carried by two oscillators,
    # k = 3/2 + 2 cos(d_s) + 1/2 cos(d_f), the weight is non-negative only when d_f = 2 d_s
    grid = [2 * pi * i / 2000 for i in range(2000)]
    free = min(1.5 + 2 * cos(a) + 0.5 * cos(b) for a in grid[::10] for b in grid[::10])
    locked = min(1.5 + 2 * cos(a) + 0.5 * cos(2 * a) for a in grid)
    rows = []
    for off in (0.10, 0.25, 0.50, 1.00):
        m = min(1.5 + 2 * cos(a) + 0.5 * cos(2 * a + off) for a in grid)
        rows.append((off, m / 4.0))
    ok = abs(free + 1.0) < 1e-9 and abs(locked) < 1e-9 and all(v < 0 for _, v in rows)
    report("H1 two-oscillator kernel is a valid weight only at the 2:1 lock", ok,
           f"minimum unlocked {free:+.3f}, locked 2:1 {locked:+.1e}; with an offset mismatch the minimum as a share of the peak is "
           + ", ".join(f"{o:.2f} rad {100 * v:+.1f}%" for o, v in rows))


def check_p():
    # 3.7.5 P1: a uniform leak plus a floor ranks by initial surprise with no ranking rule
    rng = random.Random(20261214 + 5)
    rho, theta = 0.05, 0.01
    a0 = [exp(rng.uniform(-3.0, 3.0)) for _ in range(200)]
    life, worst = [], 0.0
    for a in a0:
        x, n = a, 0
        while x >= theta:
            x *= (1 - rho); n += 1
        life.append(n)
        worst = max(worst, abs(n - log(a / theta) / -log(1 - rho)))
    order_a = sorted(range(200), key=lambda i: a0[i])
    inversions = sum(1 for i, j in zip(order_a, order_a[1:]) if life[i] > life[j])
    report("P1 uniform leak with a floor: lifetime = ln(a0/floor)/(-ln(1-rho)), ordered by initial surprise",
           worst <= 1.0 + 1e-9 and inversions == 0,
           f"200 items, rho {rho}, floor {theta}: largest gap to the formula {worst:.3f} steps (rounding to a whole step), "
           f"{inversions} order inversions; lifetimes {min(life)} to {max(life)} steps")
    # P2: one recall that retires surprise s (gain e^s) extends the lifetime by s/(-ln(1-rho))
    a, s_gain = 1.0, 0.7
    def lifetime(pump_at):
        x, n = a, 0
        while x >= theta:
            x *= (1 - rho); n += 1
            if n == pump_at:
                x *= exp(s_gain)
        return n
    base, pumped = lifetime(-1), lifetime(20)
    pred = s_gain / -log(1 - rho)
    report("P2 a recall that retires surprise extends the lifetime by s/(-ln(1-rho))", abs((pumped - base) - pred) <= 1.0,
           f"lifetime {base} steps, {pumped} after one recall worth {s_gain} nats at step 20; predicted extension {pred:.2f}")
    # P3: the bound alone gives a stall; decay needs the leak
    budget = 2.0                       # total surprise that can be retired, F(start) - F(floor)
    gains = [budget * 0.5 ** (t + 1) for t in range(400)]   # any sequence summing to the budget
    x0 = x1 = 1.0
    for gt in gains:
        x0 = exp(gt) * x0              # rho = 0
        x1 = (1 - rho) * exp(gt) * x1  # rho > 0
    for _ in range(2000):
        x1 *= (1 - rho)
    report("P3 bounded free energy alone stalls the amplitude; decay needs rho > 0", abs(x0 - exp(budget)) < 1e-9 and x1 < 1e-30,
           f"budget {budget} nats: with rho = 0 the amplitude stops at {x0:.4f} = e^budget and stays; with rho = {rho} it falls to {x1:.1e}")
    # P4: a decay that treats every direction alike is a scalar; any other one prefers an axis and reorders
    c, s_ = cos(0.7), sin(0.7)
    def rot(v): return (c * v[0] - s_ * v[1], s_ * v[0] + c * v[1])
    def dec(v, d): return (d[0] * v[0], d[1] * v[1])
    v = (0.3, 1.1)
    def defect(d):
        p, q = dec(rot(v), d), rot(dec(v, d))
        return hypot(p[0] - q[0], p[1] - q[1])
    iso, aniso = defect((0.9, 0.9)), defect((0.9, 0.6))
    big, small = (0.0, 1.0), (0.8, 0.0)          # |big| > |small|
    nb = hypot(*dec(big, (0.9, 0.6))); ns = hypot(*dec(small, (0.9, 0.6)))
    report("P4 only a scalar decay commutes with rotation; a non-scalar one reorders memories",
           iso < 1e-12 and aniso > 0.05 and ns > nb,
           f"commutator defect: scalar {iso:.1e}, non-scalar {aniso:.3f}; under the non-scalar decay norms 1.00 and 0.80 become {nb:.2f} and {ns:.2f}")


def check_x():
    # 3.7.6 X1: the threshold rule of "The Driving Mechanism" (A' = A + eps below Amax, A' = A - Amax + delta at it)
    # is first order and bounded; it does not produce A(n+1) = A(n) + A(n-1), which is unbounded
    amax, delta, eps = 1.0, 0.1, 0.13
    a, seq = 0.2, []
    for _ in range(4000):
        a = saw(a, amax, delta, eps)
        seq.append(a)
    ratios = [seq[i + 1] / seq[i] for i in range(3000, 3999)]
    f0, f1 = 1.0, 1.0
    for _ in range(60):
        f0, f1 = f1, f0 + f1
    report("X1 the threshold rule is a bounded sawtooth, not the Fibonacci recursion",
           max(seq) < amax + eps and min(ratios) < 0.5 and max(ratios) > 1.1 and f1 > 1e12,
           f"threshold rule: max {max(seq):.3f}, step ratios range {min(ratios):.2f} to {max(ratios):.2f} (no limit); "
           f"A(n+1) = A(n) + A(n-1) reaches {f1:.1e} after 60 steps, so it cannot stay under Amax")
    # X2: where Fibonacci numbers do follow from golden winding: the times of closest return
    phi = (1 + sqrt(5)) / 2
    best, rec = 1.0, []
    for n in range(1, 2000):
        d = abs(n * phi - round(n * phi))
        if d < best:
            best = d; rec.append(n)
    fib = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597]
    report("X2 closest-return times of the golden rotation are the Fibonacci numbers", rec == fib,
           f"record returns below 2000 steps at n = {rec}")
    # X3: on log-amplitude the crossing is a constant shift; with the crossing count kept nothing is lost
    rng = random.Random(20261214 + 6)
    U, u, k, total, u_reset, lost = 0.7, 0.0, 0, 0.0, 0.0, 0.0
    for _ in range(5000):
        g = rng.uniform(0.0, 0.2)
        total += g
        u, dk = log_shift(u, g, U)
        k += dk
        u_reset += g
        if u_reset >= U:
            lost += u_reset - U
            u_reset = 0.0
    report("X3 crossing as a shift of log-amplitude with the count kept loses nothing; a reset does",
           abs(u + k * U - total) < 1e-9 and 0 <= u < U and lost > 1.0,
           f"5000 turns: carried residual {u:.4f} + {k} crossings x {U} = {u + k * U:.4f} against {total:.4f} supplied; "
           f"a reset to zero at each crossing has discarded {lost:.2f} of residual in total")
    # X4: with a leak the crossing is conditional: it happens iff the fixed point c/(1-G) exceeds the threshold
    def crosses(G, c, amax=1.0):
        a = 0.0
        for _ in range(100000):
            a = recur(a, G, c)
            if a >= amax:
                return True
        return False
    lo, hi = crosses(0.9, 0.09), crosses(0.9, 0.11)
    report("X4 under a leak the threshold is reached only if c/(1-G) > Amax", (not lo) and hi,
           f"G = 0.9: c = 0.09 plateaus at {0.09 / 0.1:.2f} and never crosses; c = 0.11 (fixed point {0.11 / 0.1:.2f}) crosses")
    # X5: the figure-eight is the plane shadow of the 2:1 clock (Gerono's lemniscate); it is periodic;
    # at the crossing the fast phase agrees and the slow phase differs by pi; Bernoulli's branches cross at pi/2
    worst = 0.0
    for i in range(1000):
        t = 2 * pi * i / 1000
        x, y = cos(t), 0.5 * sin(2 * t)
        worst = max(worst, abs(x ** 4 - (x * x - y * y)))
    t1, t2 = pi / 2, 3 * pi / 2
    same_point = hypot(cos(t1) - cos(t2), 0.5 * sin(2 * t1) - 0.5 * sin(2 * t2))
    fast_gap = abs(((2 * t2 - 2 * t1) + pi) % (2 * pi) - pi)
    slow_gap = t2 - t1
    def bern(t): return (cos(t) / (1 + sin(t) ** 2), cos(t) * sin(t) / (1 + sin(t) ** 2))
    def vel(t, h=1e-6):
        a_, b_ = bern(t - h), bern(t + h)
        return ((b_[0] - a_[0]) / (2 * h), (b_[1] - a_[1]) / (2 * h))
    v1, v2 = vel(t1), vel(t2)
    ang = math.acos((v1[0] * v2[0] + v1[1] * v2[1]) / (hypot(*v1) * hypot(*v2)))
    per = hypot(bern(0.3)[0] - bern(0.3 + 2 * pi)[0], bern(0.3)[1] - bern(0.3 + 2 * pi)[1])
    report("X5 the lemniscate is the plane shadow of the 2:1 lock, and it is a periodic orbit",
           worst < 1e-12 and same_point < 1e-12 and fast_gap < 1e-12 and abs(slow_gap - pi) < 1e-12
           and abs(ang - pi / 2) < 1e-6 and per < 1e-12,
           f"(cos t, 1/2 sin 2t) satisfies x^4 = x^2 - y^2 to {worst:.1e}; the two passes through the crossing have fast-phase gap "
           f"{fast_gap:.1e} and slow-phase gap {slow_gap:.4f} (pi); Bernoulli branches cross at {ang:.4f} rad; both curves repeat exactly after 2 pi")
    # X6: absorption plus the uniform leak: an item the model learns to predict stops being re-pumped and is
    # dropped; one it cannot absorb persists, with no rule that tells them apart
    rho, theta, s0 = 0.05, 0.01, 0.6
    def life(absorb, steps=20000):
        a, s = 1.0, s0
        for n in range(1, steps + 1):
            a *= (1 - rho)
            if n % 10 == 0:          # recalled every 10 steps
                a *= exp(s); s *= absorb
            if a < theta:
                return n
        return None
    dead, alive = life(0.7), life(1.0)
    need = -10 * log(1 - rho)
    report("X6 absorption plus a uniform leak drops what the model has learned to predict and keeps what it cannot",
           dead is not None and alive is None and s0 > need,
           f"recall every 10 steps worth {s0} nats (break-even {need:.3f}): absorbed item (recall gain x0.7 each time) gone at step {dead}; "
           f"unabsorbed item still held after 20000 steps")


def q_from(x):
    scaled = float(x) * 2147483648.0
    if scaled >= 0.0:
        return int(math.floor(scaled + 0.5))
    return int(math.ceil(scaled - 0.5))


def q_mul(a, b):
    return (a * b) >> 31


def q_to(raw):
    return raw / 2147483648.0


# --------------------------------------------------------------------------
# Machine-independent numbers for the vector file.
#
# cos, sin, asin, exp and log of the platform's math library may differ in
# the last bit from one machine to another, and so may a float power. The
# vector file is compared byte for byte, so every such value in it is
# computed in decimal arithmetic at 60 digits and rounded once to the
# nearest double. +, -, *, / and sqrt on doubles are exact by IEEE 754 and
# are used as they are.
import decimal as _decimal

_CTX = _decimal.Context(prec=60, rounding=_decimal.ROUND_HALF_EVEN)


def _dec(x):
    return _CTX.create_decimal(repr(float(x))) if not isinstance(x, _decimal.Decimal) else x


def _dec_exact(x):
    """The exact value of a double."""
    return _decimal.Decimal(float(x))


def _sin_cos_dec(x):
    """sin and cos of an exact double by Taylor series at 60 digits."""
    x = _dec_exact(x)
    eps = _decimal.Decimal(10) ** -58
    term = _decimal.Decimal(1)
    c = _decimal.Decimal(1)
    s = _decimal.Decimal(0)
    k = 0
    while True:
        k += 1
        term = _CTX.divide(_CTX.multiply(term, x), _decimal.Decimal(k))
        if k % 4 == 1:
            s = _CTX.add(s, term)
        elif k % 4 == 2:
            c = _CTX.subtract(c, term)
        elif k % 4 == 3:
            s = _CTX.subtract(s, term)
        else:
            c = _CTX.add(c, term)
        if abs(term) < eps and k > abs(x):
            return s, c


def xcos(x):
    return float(_sin_cos_dec(x)[1])


def xsin(x):
    return float(_sin_cos_dec(x)[0])


def xexp(x):
    return float(_CTX.exp(_dec_exact(x)))


def xlog(x):
    return float(_CTX.ln(_dec_exact(x)))


def xasin(x):
    """asin of an exact double in (-1, 1), by Newton on sin at 60 digits."""
    target = _dec_exact(x)
    # The seed is x itself, not the platform's asin: the result must not
    # depend on a library value. Newton on sin converges from x on (-1, 1).
    y = target
    for _ in range(40):
        s, c = _sin_cos_dec_dec(y)
        y = _CTX.subtract(y, _CTX.divide(_CTX.subtract(s, target), c))
    return float(y)


def _sin_cos_dec_dec(x):
    eps = _decimal.Decimal(10) ** -58
    term = _decimal.Decimal(1)
    c = _decimal.Decimal(1)
    s = _decimal.Decimal(0)
    k = 0
    while True:
        k += 1
        term = _CTX.divide(_CTX.multiply(term, x), _decimal.Decimal(k))
        if k % 4 == 1:
            s = _CTX.add(s, term)
        elif k % 4 == 2:
            c = _CTX.subtract(c, term)
        elif k % 4 == 3:
            s = _CTX.subtract(s, term)
        else:
            c = _CTX.add(c, term)
        if abs(term) < eps and k > abs(x):
            return s, c


def xpowi(x, n):
    """x^n for a double x and an integer n >= 0, rounded once."""
    return float(_CTX.power(_dec_exact(x), n))


def xkernel(n, d):
    """(1 + cos d)^n rounded once from 60 digits."""
    c = _sin_cos_dec(d)[1]
    return float(_CTX.power(_CTX.add(_decimal.Decimal(1), c), n))


def leaked_q(amplitude, dt, rho, theta):
    if rho == 0.0 or dt == 0:
        return amplitude
    keep = q_from(1.0 - rho)
    q = q_from(amplitude)
    for _ in range(dt):
        if q_to(q) < theta:
            break
        q = q_mul(q, keep)
    return q_to(q)


def kernel_run_lines():
    """One running state, f64 readout, and a Q32.31 bound. The last step is
    a readout at the phase reversal (query = key + pi)."""
    n, eps, leak = 2, 1e-3, 0.0
    steps = [
        (0.2, 1.0, 0.5, 0.2),
        (0.5, 1.0, -0.25, 0.5),
        (pi, 1.0, 1.0, 0.0),
    ]
    width = 2 * n + 1
    z = [0.0] * width
    s = [0.0] * width
    wsum = 0.0
    wv = 0.0
    out = []
    for phase, weight, value, query in steps:
        keep = 1.0 - leak
        z = [x * keep for x in z]
        s = [x * keep for x in s]
        wsum *= keep
        wv *= keep
        f = phi_of(n, phase)
        for j in range(width):
            z[j] += weight * f[j]
            s[j] += weight * f[j] * value
        wsum += weight
        wv += weight * value
        q = phi_of(n, query)
        norm = eps * wsum + sum(q[j] * z[j] for j in range(width))
        numer = eps * wv + sum(q[j] * s[j] for j in range(width))
        readout = numer / norm
        bound = max(1e-9, 1.6e-8 * wsum * (2 ** n) * (abs(value) + abs(readout)) / abs(norm))
        out.append(
            f"KRUN {n:08x} {hx(eps)} {hx(leak)} {hx(phase)} {hx(weight)} {hx(value)} {hx(query)} {hx(readout)} {hx(bound)}"
        )
    return out


def phi_of(n, theta):
    c = coeffs(n)
    f = [sqrt(c[0])]
    for m in range(1, n + 1):
        scale = sqrt(c[m])
        f.append(scale * xcos(m * theta))
        f.append(scale * xsin(m * theta))
    return f


def clock_slip_line():
    """Three kicks of 1.5 at positions 50, 51 and 52. The lock slips once."""
    step, coupling, detune, sigma = 0.2, 0.16, 0.0, 0.0
    steps, kick_from, kick_to, kick = 400, 50, 53, 1.5
    slips, position = simulate_lock_slip(step, coupling, detune, sigma, steps, kick_from, kick_to, kick)
    slow = step / 2
    return (
        f"CSL {hx(step)} {hx(coupling)} {hx(detune)} {hx(sigma)} {steps:08x} "
        f"{kick_from:08x} {kick_to:08x} {hx(kick)} {slips:08x} {position:08x} {hx(slow)}"
    )


def simulate_lock_slip(step, coupling, detune, sigma, steps, kick_from, kick_to, kick):
    tau = 2 * pi
    fast_frac, fast_wind = 0.0, 0
    slow_frac, slow_wind = 0.0, 0
    # start locked at asin(D/K) = 0
    slips = 0
    position = 0
    seen = 0

    def add(frac, wind, delta):
        q = delta / tau
        whole = int(q)
        rem = delta - whole * tau
        if rem >= tau:
            rem -= tau
            whole += 1
        elif rem < 0.0:
            rem += tau
            whole -= 1
        wind += whole
        frac += rem
        if frac >= tau:
            frac -= tau
            wind += 1
        elif frac < 0.0:
            frac += tau
            wind -= 1
        return frac, wind

    def offset():
        winds = fast_wind - 2 * slow_wind
        frac = fast_frac - 2 * slow_frac
        return winds * tau + frac

    for i in range(steps):
        from_turn = int(round(offset() / tau))
        disturbance = kick if kick_from <= i < kick_to else 0.0
        psi = offset()
        dpsi = detune - coupling * xsin(psi) + disturbance
        slow_step = step / 2
        fast_step = slow_step * 2 + dpsi
        fast_frac, fast_wind = add(fast_frac, fast_wind, fast_step)
        slow_frac, slow_wind = add(slow_frac, slow_wind, slow_step)
        to_turn = int(round(offset() / tau))
        if to_turn != from_turn:
            slips += 1
            if slips == 1:
                position = i
                seen = 1
    return slips, position if seen else 0


def ledger_cross_line():
    rho, drive, threshold, octave, gain, amplitude, turns = 0.1, 0.05, 1.0, 0.7, 1.5, 0.8, 12
    a = amplitude
    u = xlog(a)
    crossings = 0
    for _ in range(turns):
        prev = xexp(u)
        nxt = (1.0 - rho) * gain * prev + drive
        u = xlog(nxt)
        extra = 0
        if nxt >= threshold:
            whole = math.floor((u - xlog(threshold)) / octave)
            extra = int(whole) if whole > 0 else 0
            u -= extra * octave
            cur = xexp(u)
            guard = 0
            while cur >= threshold and guard < 4:
                u -= octave
                extra += 1
                cur = xexp(u)
                guard += 1
        crossings += extra
    final = xexp(u)
    return (
        f"LXN {hx(rho)} {hx(drive)} {hx(threshold)} {hx(octave)} {hx(gain)} "
        f"{hx(amplitude)} {turns:08x} {hx(final)} {crossings:08x}"
    )


def hold_extra_lines():
    rho, theta, a0 = 0.05, 0.01, 1.0
    recall_at, surprise, query_at = 4, 0.3, 8
    after = leaked_q(a0, recall_at, rho, theta) * xexp(surprise)
    later = leaked_q(after, query_at - recall_at, rho, theta)
    fresh = 1.25
    return [
        f"HRC {hx(rho)} {hx(theta)} {hx(a0)} {recall_at:08x} {hx(surprise)} {query_at:08x} {hx(later)}",
        f"HMM {hx(rho)} {hx(theta)} {hx(a0)}",
        f"HRM {hx(rho)} {hx(theta)} {hx(a0)} {hx(fresh)}",
    ]


def hx(x):
    """IEEE-754 bits of a float, as 16 hex digits. Same integer `f64::to_bits` prints."""
    return struct.pack(">d", float(x)).hex()


def vector_text():
    """Reference lines for `om-server d2 verify`. Plain text, hex only.

    Every value is exact double arithmetic or one rounding of a 60-digit
    decimal result, so the text is the same on every machine. The committed
    copy is `scripts/verify/d2_vectors.txt`; check V1 compares the two.

    The numbers are the same formulas the checks above use. K1 is
    `(1 + cos Δ)^n`. CLK is the F1 coupling `K = 0.16`, `σ = 0.05`, and the
    stationary offset `asin(D/K)` and width `σ/√(1−r²)`. LED is the unfed
    balance `a' = (1−ρ) a + c` (g = 1). HLD is `a·(1−ρ)^Δt`.
    """
    lines = []
    for n in range(1, 9):
        for i in range(32):
            d = -pi + 2 * pi * i / 32
            lines.append(f"K1 {n:08x} {hx(d)} {hx(xkernel(n, d))}")
    step = 0.2
    for detune in (0.0, 0.05):
        coupling, sigma, count = 0.16, 0.05, 32
        r = 1.0 - sqrt(coupling * coupling - detune * detune)
        width = sigma / sqrt(1.0 - r * r)
        offset = xasin(detune / coupling) if detune else 0.0
        lines.append(
            f"CLK {hx(step)} {hx(coupling)} {hx(detune)} {hx(sigma)} {count:08x} {hx(offset)} {hx(width)}"
        )
    rho, drive, threshold, octave, gain, amplitude, turns = 0.1, 0.02, 10.0, 1.0, 1.0, 1.0, 40
    a = amplitude
    for _ in range(turns):
        a = (1.0 - rho) * gain * a + drive
    lines.append(
        f"LED {hx(rho)} {hx(drive)} {hx(threshold)} {hx(octave)} {hx(gain)} {hx(amplitude)} {turns:08x} {hx(a)}"
    )
    rho, theta, a0, dt = 0.05, 0.01, 1.0, 10
    lines.append(
        f"HLD {hx(rho)} {hx(theta)} {hx(a0)} {dt:08x} 01 {hx(a0 * xpowi(1.0 - rho, dt))}"
    )
    gone_dt = 40
    gone = 0.02 * xpowi(1.0 - rho, gone_dt)
    assert gone < theta
    lines.append(f"HLD {hx(rho)} {hx(theta)} {hx(0.02)} {gone_dt:08x} 00 {hx(gone)}")
    lines.extend(kernel_run_lines())
    lines.append(clock_slip_line())
    lines.append(ledger_cross_line())
    lines.extend(hold_extra_lines())
    return "\n".join(lines) + "\n"


VECTORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d2_vectors.txt")


def write_vectors(directory):
    os.makedirs(directory, exist_ok=True)
    text = vector_text()
    path = os.path.join(directory, "vectors.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write(text)
    print(f"wrote {text.count(chr(10))} vector lines to {path}")


def check_vectors():
    """V1. The committed vector file is what this machine generates, byte for byte.

    A difference is drift: a platform math call has entered a generator, or
    the file was edited by hand. Printed here and not through report(), which
    is one line per derivation check.
    """
    import hashlib
    text = vector_text().encode("utf-8")
    try:
        with open(VECTORS, "rb") as f:
            committed = f.read()
    except OSError as e:
        committed = None
        detail = f"cannot read {VECTORS}: {e}"
    if committed is not None:
        same = committed == text
        detail = (f"sha256 {hashlib.sha256(text).hexdigest()}" if same else
                  f"generated sha256 {hashlib.sha256(text).hexdigest()} is not committed "
                  f"sha256 {hashlib.sha256(committed).hexdigest()}")
    else:
        same = False
    name = "V1 the committed vector file reproduces byte for byte on this machine"
    print(f"[{'PASS' if same else 'FAIL'}] {name}: {detail}")
    if not same:
        FAILS.append(name)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    vectors = None
    if argv[:1] == ["--vectors"]:
        if len(argv) != 2:
            print("usage: toroidal_math_check.py [--vectors DIR]", file=sys.stderr)
            return 2
        vectors = argv[1]
    elif argv:
        print(f"unknown argument {argv[0]}", file=sys.stderr)
        return 2
    check_k1(); check_k2(); check_k3_k4(); check_k5(); check_k6()
    check_l1(); check_l2(); check_l3(); check_l6()
    check_w1(); check_w2(); check_g(); check_d(); check_e(); check_t(); check_f(); check_h(); check_p(); check_x()
    if vectors is not None and not FAILS:
        write_vectors(vectors)
    check_vectors()
    print(f"\n{'ALL CHECKS PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
