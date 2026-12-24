#!/usr/bin/env python3
"""Checks for ONE_MIND section 3.7.13: the TPPE formalization re-derived (H3 x T2, the 2:1 clock).

Provenance: written in this repository (2026-12-24, thread "Research and redesign the toroidal kernel"). Standard
library only, f64. Each check is an identity or a fixed point stated in 3.7.13 and proved there by hand; this
script only confirms the algebra numerically. No model, no weights, no measured claim about any model.
The constants 0.1, 0.05, 0.3, 0.15 are the source's (PLE-Harness tppe.rs test config and core_lm torus.rs).
"""
import math, random, sys

R = random.Random(20261224)
fails = []
def check(tag, ok, msg):
    print(f"{'PASS' if ok else 'FAIL'}  {tag}  {msg}")
    if not ok: fails.append(tag)

# H1. On the upper sheet the angular part of the metric is sinh^2(u): a phase kept as a direction has no
#     resolution at the origin and a resolution that depends on the radius.
def sheet(u, th): return (math.cosh(u), math.sinh(u)*math.cos(th), math.sinh(u)*math.sin(th))
def dH(a, b):
    ip = a[0]*b[0] - a[1]*b[1] - a[2]*b[2]
    return math.acosh(max(1.0, ip))
worst = 0.0
for _ in range(2000):
    u = R.uniform(0.0, 6.0); t = R.uniform(-math.pi, math.pi); d = R.uniform(-math.pi, math.pi)
    lhs = math.cosh(dH(sheet(u, t), sheet(u, t+d)))
    rhs = 1.0 + math.sinh(u)**2 * (1.0 - math.cos(d))
    worst = max(worst, abs(lhs-rhs)/rhs)
check("H1a", worst < 1e-9, f"cosh d = 1 + sinh^2 u (1 - cos D), worst relative gap {worst:.1e}")
check("H1b", max(dH(sheet(0.0, 0.0), sheet(0.0, d)) for d in (0.1, 1.0, 3.0)) == 0.0, "at u = 0 every phase is the same point")
r = [dH(sheet(u, 0.0), sheet(u, 1e-3))/1e-3 for u in (0.01, 1.0, 5.0)]
check("H1c", all(abs(x/math.sinh(u)-1) < 1e-3 for x, u in zip(r, (0.01, 1.0, 5.0))), f"distance per radian of phase = sinh u: {r[0]:.4f}, {r[1]:.4f}, {r[2]:.2f}")

# T1. Two circles in orthogonal planes of R^4 (Clifford torus). The source's torus_distance_sq is half its chord^2.
def clif(f, s): return (math.cos(f), math.sin(f), math.cos(s), math.sin(s))
worst = 0.0
for _ in range(2000):
    f1, s1, f2, s2 = (R.uniform(-9, 9) for _ in range(4))
    a, b = clif(f1, s1), clif(f2, s2)
    chord2 = sum((x-y)**2 for x, y in zip(a, b))
    src = (1-math.cos(f1-f2)) + (1-math.cos(s1-s2))
    worst = max(worst, abs(chord2 - 2*src))
check("T1", worst < 1e-12, f"chord^2 = 2[(1-cos Df)+(1-cos Ds)], worst gap {worst:.1e}; the resolution does not depend on any radius")

# T2. The lock line (2,1) and the lock error psi = f - 2s are orthogonal coordinates of the flat torus.
worst = 0.0
for _ in range(2000):
    df, ds = R.uniform(-3, 3), R.uniform(-3, 3)
    along, across = (2*df + ds)/math.sqrt(5), (df - 2*ds)/math.sqrt(5)
    worst = max(worst, abs(along**2 + across**2 - (df*df + ds*ds)))
check("T2", worst < 1e-12 and 2*1 + 1*(-2) == 0, f"df^2+ds^2 = along^2 + across^2 with across = psi/sqrt5, worst gap {worst:.1e}")

# C1. The 2:1 recurrence (tppe.rs): psi' = psi + delta - K sin psi, K = Kf + 2 Ks. Fixed point sin psi* = delta/K.
def run21(wf, ws, kf, ks, n, f=0.0, s=0.0):
    for _ in range(n):
        psi = f - 2*s
        f, s = f + wf - kf*math.sin(psi), s + ws + ks*math.sin(psi)
    return f, s
Kf, Ks = 0.3, 0.15; K = Kf + 2*Ks
worst = 0.0; worstr = 0.0
for _ in range(200):
    delta = R.uniform(-0.9*K, 0.9*K); ws = R.uniform(0.01, 0.2); wf = 2*ws + delta
    f, s = run21(wf, ws, Kf, Ks, 4000, R.uniform(-1, 1), R.uniform(-1, 1))
    psi = (f - 2*s + math.pi) % (2*math.pi) - math.pi
    worst = max(worst, abs(math.sin(psi) - delta/K))
    f2, s2 = run21(wf, ws, Kf, Ks, 1, f, s)
    worstr = max(worstr, abs((f2-f)/(s2-s) - 2.0))
check("C1a", worst < 1e-9, f"200 random detunings inside |delta| < 0.9 K (K = {K}): sin psi* = delta/K, worst gap {worst:.1e}")
check("C1b", worstr < 1e-9, f"locked step ratio fast:slow = 2, worst gap {worstr:.1e}")
f, s = run21(0.1, 0.05, Kf, Ks, 5000)
check("C1c", abs(f - 2*s) == 0.0, "coded rates 0.1 / 0.05 with no drive: delta = 0, psi = 0 exactly at every step (the clock at rest)")
out = 0
for _ in range(100):
    delta = R.choice((-1, 1))*R.uniform(1.05*K, 2*K)
    f, s = run21(0.1 + delta, 0.05, Kf, Ks, 4000)
    f2, s2 = run21(0.1 + delta, 0.05, Kf, Ks, 4000 + 2000)
    if abs((f2-f)/(s2-s) - 2.0) > 1e-3: out += 1
check("C1d", out == 100, f"|delta| > K: no lock in {out} of 100 (the phase slips)")

# C2. The coupling in core_lm torus.rs: k sin(s - f) and k sin(f - s). That is a ONE TO ONE lock, not 2:1.
def run11(wf, ws, kf, ks, n):
    f = s = 0.0; pf = ps = 0.0
    for _ in range(n):
        pf, ps = f, s
        f, s = f + wf + kf*math.sin(s - f), s + ws + ks*math.sin(f - s)
    return f, s, f-pf, s-ps
PI = math.pi  # the source keeps phases in pi-units: 0.1 means 0.1 pi rad
def run11_pi(n):
    f = s = 0.0; pf = ps = 0.0
    for _ in range(n):
        pf, ps = f, s
        f, s = f + 0.1 + 0.3*math.sin(PI*(s - f)), s + 0.05 + 0.15*math.sin(PI*(f - s))
    return f, s, f-pf, s-ps
f, s, stf, sts = run11_pi(4096)
common = (0.15*0.1 + 0.3*0.05)/(0.3 + 0.15)
check("C2a", abs(stf - common) < 1e-9 and abs(sts - common) < 1e-9, f"both phases step {stf:.6f} = (ks wf + kf ws)/(kf+ks) = {common:.6f}: ratio 1, not 2")
check("C2b", abs(math.sin(PI*(f - s)) - 0.05/0.45) < 1e-9, f"held apart by {f-s:.6f} with sin(pi x) = (wf-ws)/(kf+ks); the source run printed 0.066667 and 0.035441")
check("C2c", abs((f - 2*s) - (-273.019411)) < 1e-3, f"psi = f - 2s is not held: {f-2*s:.6f} at 4,096 (source run: -273.019411)")

# K1. First note and octave: (1 + cos d)^2 = 3/2 + 2 cos d + 1/2 cos 2d. With the slow phase as the first
#     harmonic and the fast as the second, the weight is non-negative only on the 2:1 line.
worst = max(abs((1+math.cos(d))**2 - (1.5 + 2*math.cos(d) + 0.5*math.cos(2*d))) for d in (R.uniform(-9, 9) for _ in range(2000)))
check("K1a", worst < 1e-12, f"harmonic identity, worst gap {worst:.1e}")
g = [i*2*math.pi/720 for i in range(720)]
mn_locked = min(1.5 + 2*math.cos(d) + 0.5*math.cos(2*d) for d in g)
mn_free = min(1.5 + 2*math.cos(a) + 0.5*math.cos(b) for a in g for b in g[::8])
check("K1b", abs(mn_locked) < 1e-12 and abs(mn_free + 1.0) < 1e-9, f"least weight: locked {mn_locked:.1e}, unlocked {mn_free:.3f}")

# Q1. Hands of a clock: with each phase read to q levels, an m:1 locked pair tells m q places in one slow turn.
ok = True
for m in (1, 2, 3, 12):
    for q in (8, 16, 64):
        N = 200*m*q
        cells = len({(int(q*(i+0.5)/N), int(q*((m*(i+0.5)/N) % 1.0))) for i in range(N)})
        ok &= (cells == min(m*q, q*q))
check("Q1", ok, "m:1 lock at q levels per phase tells min(m q, q^2) places a slow turn (2:1 gives 2q: one more bit, same range)")

# A. The atlas paper (Elle docs/atlas.tex, section "The Mixed-Curvature Space"): M = H^n x T^n with
#    d_M^2 = w_h d_H^2 + w_t d_T^2, d_T the phi-weighted geodesic circle distance; winding by wrapped increments.
PHI = (1 + 5**0.5)/2
def ball(u, th): r = math.tanh(u/2); return (r*math.cos(th), r*math.sin(th))
def dB(a, b):
    n = (a[0]-b[0])**2 + (a[1]-b[1])**2
    return math.acosh(1 + 2*n/((1-a[0]**2-a[1]**2)*(1-b[0]**2-b[1]**2)))
worst = 0.0
for _ in range(2000):
    u1, u2 = R.uniform(0, 5), R.uniform(0, 5); t1, t2 = R.uniform(-3, 3), R.uniform(-3, 3)
    x, y = dB(ball(u1, t1), ball(u2, t2)), dH(sheet(u1, t1), sheet(u2, t2))
    worst = max(worst, abs(x-y)/max(y, 1e-9))
check("A1", worst < 1e-6, f"the paper's Poincare-ball distance equals the Lorentz-sheet distance (ball radius tanh(u/2)), worst relative gap {worst:.1e}")
def circ(a, b): d = abs(a-b) % (2*math.pi); return min(d, 2*math.pi-d)
def dT(a, b): return math.sqrt(sum(PHI**-(k+1) * circ(a[k], b[k])**2 for k in range(2)))
def dM(a, b, wh=0.5, wt=0.5): return math.sqrt(wh*dH(sheet(*a[0]), sheet(*b[0]))**2 + wt*dT(a[1], b[1])**2)
def rp(): return ((R.uniform(0, 4), R.uniform(-3, 3)), (R.uniform(-9, 9), R.uniform(-9, 9)))
viol = 0
for _ in range(20000):
    a, b, c = rp(), rp(), rp()
    if dM(a, c) > dM(a, b) + dM(b, c) + 1e-9: viol += 1
check("A2", viol == 0, f"the paper's composite distance: triangle inequality broken in {viol} of 20,000 random triples")
def well(a, b): return dH(sheet(*a[0]), sheet(*b[0])) + 0.25*((1-math.cos(a[1][0]-b[1][0])) + (1-math.cos(a[1][1]-b[1][1])))
viol = 0
for _ in range(20000):
    a, b, c = rp(), rp(), rp()
    if well(a, c) > well(a, b) + well(b, c) + 1e-9: viol += 1
o = (0.0, 0.0)
ex = (well((o, (0.0, 0.0)), (o, (1.0, 0.0))), well((o, (0.0, 0.0)), (o, (0.5, 0.0))) + well((o, (0.5, 0.0)), (o, (1.0, 0.0))))
check("A3", viol > 0 and ex[0] > ex[1], f"the source's joint_well_cost (d_H + 0.25 torus chord term) is NOT a distance: triangle broken in {viol} of 20,000; e.g. direct {ex[0]:.4f} > by a midpoint {ex[1]:.4f}")
def wrap(x): return (x + math.pi) % (2*math.pi) - math.pi
N = 126
W = [round(sum(wrap(m*2*math.pi*(i+1)/N - m*2*math.pi*i/N) for i in range(N))/(2*math.pi)) for m in (1, 2)]
check("A4", W == [1, 2] and 2*2*math.pi/N < math.pi, f"the paper's curve l(t) = (t, 2t): winding vector {tuple(W)}, largest step {2*2*math.pi/N:.3f} rad, inside the Nyquist gate pi")

print(f"\n{len(fails)} failed" if fails else "\nall checks pass")
sys.exit(1 if fails else 0)
