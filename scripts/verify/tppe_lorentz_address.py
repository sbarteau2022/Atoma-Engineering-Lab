#!/usr/bin/env python3
"""TPPE read as a spiral on the Lorentz upper sheet with a two-torus phase (the author's own readings R and S).

Provenance: written in this repository (2026-12-24, thread "Research and redesign the toroidal kernel"). The
readings R and S of the sheet direction are the author's, not the source's; superseded by card part 11.5.

Card: evidence/review/toroidal-accumulator-r22.txt part 11 (predictions written and committed, with this script,
before its first run). Standard library only, f64, one seed. No model, no weights.

A position p has a TPPE state (theta_fast, theta_slow, u): the recurrence and the radial law of
PLE-Harness runtime/globalmind-runtime/src/tppe.rs (read, not copied), u = start + span (0.35 w + 0.65 ln(1 + w)),
w = (theta_fast + theta_slow) / 2 pi. The metrics compared, between positions a and b:

  flat2   Euclidean, as a rotary code with no radius: (1 - cos Dfast) + (1 - cos Dslow)
  flat32  Euclidean, 32 rotary pairs on the 1e4 ladder (what R-055 and part B of this card tested), per pair mean
  ruler   the source's joint cost with the radius alone on the sheet: |Du| + 0.25 torus          (assumption R)
  spiral  the source's joint cost with the point (cosh u, sinh u cos theta_fast, sinh u sin theta_fast, 0):
          d_H + 0.25 torus, cosh d_H = cosh Du + sinh u_a sinh u_b (1 - cos Dfast)                (assumption S)
  torus = (1 - cos Dfast) + (1 - cos Dslow), the source's torus_distance_sq; 0.25 is its joint_well_cost weight.

The source fixes the radius on the sheet and the torus phase and does not say which way the spatial part points
(ONE_MIND 3.7.1 G4, OPEN). R and S are the two readings tested; neither is the owner's ruling.

Usage: python3 scripts/verify/tppe_lorentz_address.py
"""
import math
import random

SEED = 20261224
TAU = 2 * math.pi


def states(n, span, drives, law="linlog"):
    """(theta_fast, theta_slow, u) for positions 0..n-1. drives: 'zero' or 'source' (tppe_page.rs: 0.017 and
    0.009 times (step + 1))."""
    fast = slow = 0.0
    out = []
    for step in range(n):
        w = (fast + slow) / TAU
        growth = 0.35 * w + 0.65 * math.log1p(w) if law == "linlog" else math.log1p(w)
        out.append((fast, slow, span * growth))
        s = math.sin(fast - 2 * slow)
        df, ds = ((step + 1) * 0.017, (step + 1) * 0.009) if drives == "source" else (0.0, 0.0)
        fast, slow = fast + df + 0.1 - 0.3 * s, slow + ds + 0.05 + 0.15 * s
    return out


def vers(x):
    """1 - cos x, without cancellation."""
    h = math.sin(x / 2)
    return 2 * h * h


def d_hyp(ua, ub, dtheta):
    """Distance on the sheet between rapidities ua, ub at angle dtheta. cosh d - 1 is formed without cancellation."""
    h = math.sinh((ua - ub) / 2)
    c1 = 2 * h * h + math.sinh(ua) * math.sinh(ub) * vers(dtheta)
    return 2 * math.asinh(math.sqrt(c1 / 2))


LADDER = [10000.0 ** (-(i // 2) / 16) for i in range(32)]


def cost(metric, a, b):
    torus = vers(a[0] - b[0]) + vers(a[1] - b[1])
    if metric == "flat2":
        return torus
    if metric == "flat32":
        return sum(vers(((a[0] - b[0]) if i % 2 == 0 else (a[1] - b[1])) * LADDER[i]) for i in range(32)) / 32
    if metric == "ruler":
        return abs(a[2] - b[2]) + 0.25 * torus
    if metric == "spiral":
        return d_hyp(a[2], b[2], a[0] - b[0]) + 0.25 * torus
    raise ValueError(metric)


def med(v):
    v = sorted(v)
    return v[len(v) // 2]


def cell(name, pts, metric, targets):
    n = len(pts)
    near_off, ratio, cyc = [], [], 0
    shares = {b: ([], [], []) for b in (1.0, 10.0, 100.0, 1000.0)}
    for t in targets:
        cs = [cost(metric, pts[t], pts[j]) for j in range(n)]
        wrong = [(cs[j], abs(j - t)) for j in range(n) if j != t]
        cmin, off = min(wrong)
        near_off.append(off)
        cyc += 1 if 120 <= off <= 132 else 0
        nb = min(c for c, o in wrong if o <= 8)
        far = min((c for c, o in wrong if o > 64), default=float("inf"))
        ratio.append(far / nb if nb > 0 else float("inf"))
        for beta, (sh, loc, al) in shares.items():
            ws = [math.exp(-beta * c) for c in cs]
            tot = sum(ws)
            sh.append(ws[t] / tot)
            loc.append(sum(ws[max(0, t - 8): t + 9]) / tot)
            al.append(sum(w for j, w in enumerate(ws) if abs(j - t) > 64) / tot)
    line = f"{name:34} nearest wrong at offset {med(near_off):5d} (a cycle away in {cyc:2d}/{len(targets)})"
    line += f" | far/near cost {med(ratio):9.3g} |"
    for beta, (sh, loc, al) in shares.items():
        line += f" b={beta:g}: {med(sh):.3f} {med(loc):.3f} {med(al):.3f} |"
    print(line, flush=True)


def main():
    print("Columns: the offset |j - t| of the least-cost wrong position (median over targets; how many targets have it")
    print("120 to 132 positions away, one fast-slow cycle being 125.7); far/near = least cost beyond 64 positions over")
    print("least cost within 8 (above 1: neighbours are nearest; below 1: a far position is nearer than any neighbour);")
    print("then for softmax(-beta cost) at four beta: share on the target, mass within 8, mass beyond 64.")
    rng = random.Random(SEED)
    n = 16384
    late = [rng.randrange(2000, n) for _ in range(48)]
    early = [rng.randrange(0, 500) for _ in range(48)]
    print()
    print(f"A. Zero drives (the arm of R-055 and of this card's part B), {n} positions, 48 targets in [2000, {n}).")
    for span in (0.01, 0.1, 1.0):
        pts = states(n, span, "zero")
        print(f"  span {span}: u at the last position {pts[-1][2]:.3f}")
        for metric in ("flat2", "flat32", "ruler", "spiral"):
            if span != 0.01 and metric.startswith("flat"):
                continue
            cell(f"  span {span:<5} {metric}", pts, metric, late)
    print()
    print("B. The same, 48 targets in [0, 500): the flat middle of the sheet.")
    for span in (0.01, 1.0):
        pts = states(n, span, "zero")
        for metric in ("ruler", "spiral"):
            cell(f"  span {span:<5} {metric}", pts, metric, early)
    print()
    print("C. The lift taken away (u constant at its value at position 8192), zero drives: what the lift adds.")
    for span in (0.01, 1.0):
        pts = states(n, span, "zero")
        u0 = pts[8192][2]
        flatu = [(f, s, u0) for f, s, _ in pts]
        cell(f"  span {span:<5} spiral, no lift", flatu, "spiral", late)
    print()
    m = 1024
    print(f"D. The source's positional drives (tppe_page.rs: 0.017 and 0.009 times step + 1), {m} positions,")
    print("   48 targets in [100, 1024). Reported, no prediction.")
    lateD = [rng.randrange(100, m) for _ in range(48)]
    for span in (0.01,):
        pts = states(m, span, "source")
        print(f"  span {span}: u at position 100 {pts[100][2]:.3f}, at the last {pts[-1][2]:.3f}; fast step at 100 "
              f"{pts[101][0] - pts[100][0]:.3f} rad, at the last {pts[-1][0] - pts[-2][0]:.3f} rad")
        for metric in ("flat2", "ruler", "spiral"):
            cell(f"  span {span:<5} {metric}", pts, metric, lateD)


if __name__ == "__main__":
    main()
