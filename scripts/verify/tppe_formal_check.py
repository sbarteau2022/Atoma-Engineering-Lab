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

# P. What the owner's papers supply (3.7.13 "From the papers").
# P1. Striking the first note rings the octave: two states on the same lock (equal psi) have Df = 2 Ds, so the
#     degree-2 weight is a function of the slow phase alone and a match on the fundamental is a match on the stack.
worst = 0.0
for _ in range(2000):
    psi, s1, s2 = R.uniform(-0.5, 0.5), R.uniform(-9, 9), R.uniform(-9, 9)
    f1, f2 = 2*s1 + psi, 2*s2 + psi
    w = 1.5 + 2*math.cos(s1-s2) + 0.5*math.cos(f1-f2)
    worst = max(worst, abs(w - (1+math.cos(s1-s2))**2))
check("P1", worst < 1e-12, f"on one lock the weight is (1 + cos Ds)^2, a function of the fundamental alone; worst gap {worst:.1e}")
# P2. POSTULATE P-K (not the papers' equation; they give none): the coupling that holds the lock is paid from
#     amplitude, K_eff = a K. Then the amplitude below which the ratio cannot be held is a* = |delta| / K.
def locked(a, delta):
    f, s = run21(0.1 + delta, 0.05, a*Kf, a*Ks, 6000)
    f2, s2 = run21(0.1 + delta, 0.05, a*Kf, a*Ks, 9000)
    return abs((f2 - 2*s2) - (f - 2*s)) < 1e-6   # psi holds still exactly when the pair is locked
worst = 0.0
for delta in (0.03, 0.12, 0.3, -0.2):
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo+hi)/2
        if locked(mid, delta): hi = mid
        else: lo = mid
    worst = max(worst, abs(hi - abs(delta)/K))
check("P2", worst < 2e-3, f"under P-K the least amplitude that holds 2:1 is |delta|/K (bisection on 4 pushes, worst gap {worst:.1e})")
# P3. The two ways the clock fails are the papers' two failures. Lock kept, lift lost: the states repeat (closed
#     orbit). Lock lost: the phase pair never returns (dispersal).
def orbit(delta, n):
    f = s = 0.0; out = []
    for _ in range(n):
        psi = f - 2*s
        f, s = f + 0.1 + delta - Kf*math.sin(psi), s + 0.05 + Ks*math.sin(psi)
        out.append((f % (2*math.pi), s % (2*math.pi)))
    return out
def nearest_return(o, skip=200):
    a = o[-1]
    return min(math.hypot(wrap(a[0]-b[0]), wrap(a[1]-b[1])) for b in o[skip:-50])
rl, ru = nearest_return(orbit(0.0, 60000)), nearest_return(orbit(1.5*K, 60000))
ol = orbit(0.0, 60000); spread_l = max(abs(wrap(f - 2*s)) for f, s in ol[200:])
ou = orbit(1.5*K, 60000); cov = len({int(8*((f-2*s) % (2*math.pi))/(2*math.pi)) for f, s in ou[200:]})
check("P3", spread_l < 1e-9 and cov == 8, f"locked, no lift: every state on the one closed curve (largest psi {spread_l:.1e}); unlocked: psi visits all {cov} of 8 sectors")


# ---- Direction on the sheet (owner 2026-12-24: golden angle; MATH-INVARIANTS.md: homogeneity, isotropic
#      suppression, forward iteration). One rule at every step = a constant turn a per step. ----
def gaps(turn, n):
    pts = sorted((k*turn) % 1.0 for k in range(n))
    g = [pts[i+1]-pts[i] for i in range(n-1)] + [1.0 - pts[-1] + pts[0]]
    return min(g), max(g)
GA = 2 - PHI                                     # golden turn as a fraction of a circle (137.507... degrees)
def worst_ratio(turn, upto=3000):
    w = 0.0
    for n in range(2, upto+1):
        lo, hi = gaps(turn, n)
        w = max(w, hi/lo if lo > 1e-12 else float("inf"))
    return w
# G1. A rational turn p/q visits q directions only and then repeats: a preferred set and a closed loop.
dirs = {round((k*3/8) % 1.0, 9) for k in range(5000)}
check("G1", len(dirs) == 8, f"turn 3/8: {len(dirs)} directions ever used in 5,000 steps (repeats after 8)")
# G2. The golden turn never repeats and stays even at every count: largest gap / smallest gap <= phi^2.
wg = worst_ratio(GA)
check("G2", wg <= PHI**2 + 1e-6, f"golden turn: largest/smallest gap at most {wg:.4f} at every count to 3,000 (phi^2 = {PHI**2:.4f})")
# G3. Other irrational turns are not as even (so 'irrational' alone does not pick golden; evenness does).
others = {"sqrt2-1": math.sqrt(2)-1, "pi-3": math.pi-3, "e-2": math.e-2}
wo = {k: worst_ratio(v) for k, v in others.items()}
check("G3", all(v > wg + 1e-6 for v in wo.values()), "worst gap ratio: " + ", ".join(f"{k} {v:.2f}" for k, v in wo.items()) + f"; golden {wg:.2f}")
# G4. What it does to neighbours: two consecutive positions at the same radius u are a golden angle apart.
a = 2*math.pi*GA
dn = {u: dH(sheet(u, 0.0), sheet(u, a)) for u in (0.5, 1.0, 3.0, 5.0)}
check("G4", all(abs(dn[u] - (2*u + 2*math.log(math.sin(a/2)))) < 0.02 for u in (3.0, 5.0)),
      "sheet distance between consecutive positions: " + ", ".join(f"u={u} {d:.3f}" for u, d in dn.items()) + " (tends to 2u - 0.141)")
# G5. One angle fills a circle, not a sphere: on the H3 sheet a direction needs two numbers. With the golden
#     turn for the azimuth and equal-area height z = 1 - 2 frac(n*t2), check which second turn spreads evenly.
def sphere_min_sep(t2, n=600):
    P = []
    for k in range(n):
        z = 1 - 2*((k*t2) % 1.0) if t2 else 0.0
        r = math.sqrt(max(0.0, 1-z*z)); th = 2*math.pi*((k*GA) % 1.0)
        P.append((r*math.cos(th), r*math.sin(th), z))
    return min(math.dist(P[i], P[j]) for i in range(n) for j in range(i))
ideal = math.sqrt(4*math.pi/600)
s0, s1 = sphere_min_sep(0.0), sphere_min_sep(1/600)
check("G5", s0 < 0.2*ideal and s1 > 0.5*ideal, f"600 directions on the sphere, least separation / even spacing: one angle only {s0/ideal:.3f}; with height stepped 1/N {s1/ideal:.3f}")


# ---- The tension (owner 2026-12-24 12:46Z: "We can redefine and check the tension"): Paper 3 asks for golden
#      ratios between channels; the clock is 2:1. What does each ratio buy, and can both hold? ----
TP = 2*math.pi
def cells(states, q=16):
    return len({tuple(int(q*((x % TP)/TP)) for x in st) for st in states})
NST = 40000; WS = 0.05
# R1. Octaves add resolution, not places. A stack locked 1:2:4:8 lies on one closed curve: the number of
#     distinguishable states grows like the top harmonic times q, never like q^k.
oct2 = cells([(n*WS, 2*n*WS) for n in range(NST)])
oct4 = cells([(n*WS, 2*n*WS, 4*n*WS, 8*n*WS) for n in range(NST)])
check("R1", oct2 <= 3*16 and oct4 <= 15*16, f"locked octave stack at 16 levels: 2 phases {oct2} states, 4 phases {oct4} states (a full 4-phase grid has {16**4})")
# R2. A golden ratio between two channels adds a dimension: the pair of slow phases fills the square.
gold2 = cells([(n*WS, n*WS*PHI) for n in range(NST)])
check("R2", gold2 == 256, f"two channels with slow rates 1 : phi at 16 levels: {gold2} of 256 states used")
# R3. Both at once: two 2:1 clocks whose slow rates are 1 : phi. Each keeps its lock; together they never close.
both = [(n*WS, 2*n*WS, n*WS*PHI, 2*n*WS*PHI) for n in range(NST)]
nb = cells(both)
def near_return(states, skip=50):
    a = states[-1]
    return min(math.sqrt(sum(wrap(x-y)**2 for x, y in zip(a, b))) for b in states[:-skip])
r_one = near_return([(n*WS, 2*n*WS) for n in range(NST)]); r_both = near_return(both)
check("R3", nb > 4*oct4 and r_both > 5*r_one, f"two golden-spaced 2:1 clocks: {nb} states (octave stack of the same size {oct4}); nearest return {r_both:.4f} against {r_one:.5f} for one clock")
# R4. The 2:1 coupling captures a golden pair unless it is weak. With the coded K = 0.6 a pair started at
#     rates phi : 1 is pulled to exactly 2 : 1. It stays golden only for K below (2 - phi) * slow rate.
def mean_ratio(k_scale, n=60000):
    f = s = 0.0
    for _ in range(n):
        psi = f - 2*s
        f, s = f + PHI*WS - k_scale*Kf*math.sin(psi), s + WS + k_scale*Ks*math.sin(psi)
    return f/s
kcrit = (2-PHI)*WS / K
r_hi, r_lo = mean_ratio(1.0), mean_ratio(0.5*kcrit)
check("R4", abs(r_hi - 2.0) < 1e-3 and abs(r_lo - PHI) < 0.05, f"golden pair under the 2:1 coupling: at coded strength ratio becomes {r_hi:.4f}; at half the critical strength it stays {r_lo:.4f} (critical K = {kcrit*K:.4f})")
# R5. A golden pair has no restoring force: a phase error put on it stays. A locked 2:1 pair removes the error from
# the lock offset psi, not from the clock: the recurrence keeps Ks*f + Kf*s fixed, so a kick k on the fast phase
# is shared by the two hands in ratio 2:1 (fast 2k*Ks/K, slow k*Ks/K). Corrected 2026-12-25 (audit A-1): the first
# version compared psi for the locked pair with the raw phase for the golden pair and read that as "gone".
def err_after(locked_pair, kick=0.3, n=400):
    f = s = 0.0; g = h = 0.0; g += kick
    for _ in range(n):
        if locked_pair:
            p1, p2 = f - 2*s, g - 2*h
            f, s = f + 0.1 - Kf*math.sin(p1), s + 0.05 + Ks*math.sin(p1)
            g, h = g + 0.1 - Kf*math.sin(p2), h + 0.05 + Ks*math.sin(p2)
        else:
            f, s, g, h = f + PHI*WS, s + WS, g + PHI*WS, h + WS
    return abs(wrap((g - 2*h) - (f - 2*s))), wrap(g - f), wrap(h - s)
(e_l, df_l, ds_l), (_, df_g, ds_g) = err_after(True), err_after(False)
kf_end, ks_end = 2*0.3*Ks/K, 0.3*Ks/K
check("R5", e_l < 1e-9 and abs(df_l - kf_end) < 1e-9 and abs(ds_l - ks_end) < 1e-9 and abs(df_g - 0.3) < 1e-9 and ds_g == 0.0,
      f"a 0.3 rad kick on the fast phase, 400 steps: locked 2:1 pair lock error {e_l:.1e}, but the hands stay moved "
      f"(fast {df_l:.4f}, slow {ds_l:.4f}; the lock restores the ratio, not the clock); uncoupled golden pair fast {df_g:.3f}")

print(f"\n{len(fails)} failed" if fails else "\nall checks pass")
sys.exit(1 if fails else 0)
