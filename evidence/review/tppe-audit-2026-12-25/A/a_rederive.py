#!/usr/bin/env python3
"""Reader A: independent re-derivation of ONE_MIND 3.7.13 numbers. Standard library only."""
import math, random
PHI = (1 + 5 ** 0.5) / 2
TP = 2 * math.pi
R = random.Random(7)
def wrap(x): return (x + math.pi) % TP - math.pi
def acosh(x): return math.acosh(max(1.0, x))

print("== S-2: distance per radian vs distance of one radian")
for u in (0.01, 1.0, 5.0):
    d1 = acosh(1 + math.sinh(u) ** 2 * (1 - math.cos(1.0)))
    print(f"u={u}: sinh u (rate) = {math.sinh(u):.4f}; actual geodesic distance between directions 1 rad apart = {d1:.4f}")

print("== S-1 in H3 (the checker used H2): ball vs sheet distance, 3D directions")
worst = 0.0
for _ in range(2000):
    def pt():
        u = R.uniform(0, 5); v = [R.gauss(0, 1) for _ in range(3)]; n = math.sqrt(sum(x * x for x in v)); v = [x / n for x in v]
        return u, v
    (u1, v1), (u2, v2) = pt(), pt()
    ip = math.cosh(u1) * math.cosh(u2) - math.sinh(u1) * math.sinh(u2) * sum(a * b for a, b in zip(v1, v2))
    dh = acosh(ip)
    b1 = [math.tanh(u1 / 2) * x for x in v1]; b2 = [math.tanh(u2 / 2) * x for x in v2]
    nn = sum((a - b) ** 2 for a, b in zip(b1, b2))
    db = acosh(1 + 2 * nn / ((1 - sum(x * x for x in b1)) * (1 - sum(x * x for x in b2))))
    worst = max(worst, abs(db - dh) / max(dh, 1e-9))
print(f"H3 ball vs Lorentz worst relative gap {worst:.1e}")

print("== C-1: lock condition is dist(delta, 2piZ) <= K, not |delta| <= K")
def psi_map(delta, K, n=20000, psi=0.3):
    for _ in range(n): psi = psi + delta - K * math.sin(psi)
    p1 = psi
    for _ in range(1000): psi = psi + delta - K * math.sin(psi)
    return p1, psi
K = 0.6
for delta in (TP + 0.3, 2 * TP - 0.2):
    p1, p2 = psi_map(delta, K)
    print(f"delta={delta:.4f} (|delta|>K={K}): wrapped psi moves by {abs(wrap(p2 - p1)):.2e} over 1000 steps; unwrapped advance per step {(p2 - p1) / 1000:.4f}")
for Kbig in (2.5, 4.0):
    p1, p2 = psi_map(0.1, Kbig)
    pts = []
    psi = p2
    for _ in range(8):
        psi = psi + 0.1 - Kbig * math.sin(psi); pts.append(round(wrap(psi), 4))
    print(f"K={Kbig}, delta=0.1 (|delta|<=K, lock 'exists'): wrapped psi sequence {pts}")

print("== P-3: unlocked (|delta|>K) can still be a CLOSED orbit (Arnold tongue p/q), not dispersal")
def rot_and_period(delta, K=0.6, trans=4000, n=4000, qmax=40):
    psi = 0.0
    for _ in range(trans): psi = psi + delta - K * math.sin(psi)
    seq = [psi]
    for _ in range(n): psi = psi + delta - K * math.sin(psi); seq.append(psi)
    rho = (seq[-1] - seq[0]) / (n * TP)
    per = None
    for q in range(1, qmax + 1):
        p = round((seq[q] - seq[0]) / TP)
        if all(abs(seq[i + q] - seq[i] - p * TP) < 1e-8 for i in range(0, 200)):
            per = (p, q); break
    return rho, per
grid = [K + (math.pi - K) * (i + 0.5) / 2000 for i in range(2000)]
locked = 0; examples = {}
for d in grid:
    rho, per = rot_and_period(d)
    if per:
        locked += 1
        examples.setdefault(per, round(d, 4))
print(f"delta in (K, pi], K=0.6: {locked} of {len(grid)} grid pushes give a periodic (closed) psi orbit with period <= 40")
print("first delta seen for some (p,q):", dict(sorted(examples.items(), key=lambda kv: kv[0][1])[:8]))

print("== C-2: the clock/deviation split is local; around the psi-circle the clock shifts")
# move across (1,-2) direction until psi has changed by 2pi; find where we land on the psi=0 clock curve
v = (TP / 5, -2 * TP / 5)   # psi = f - 2s changes by 2pi
# reduce: subtract lattice vector to land on the line through 0 in direction (2,1)
best = None
for a in range(-3, 4):
    for b in range(-3, 4):
        w = (v[0] - a * TP, v[1] - b * TP)
        if abs(w[0] - 2 * w[1]) < 1e-12: best = (a, b, w)
a, b, w = best
along = (2 * w[0] + w[1]) / math.sqrt(5)
print(f"one turn of psi along (1,-2) lands on the clock curve at along-offset {along:.4f} of its length {TP*math.sqrt(5):.4f} = {along/(TP*math.sqrt(5)):.3f} of a clock turn")

print("== C-4/K1: nonnegativity does not pick out the 2:1 line")
def w2(a, b): return 1.5 + 2 * math.cos(a) + 0.5 * math.cos(b)
g = [i * TP / 2000 for i in range(2000)]
for m in range(0, 6):
    print(f"line Dfast = {m} Dslow: least weight {min(w2(a, m * a) for a in g):+.4f}")
G = 400; nonneg = sum(1 for i in range(G) for j in range(G) if w2(i * TP / G, j * TP / G) >= 0)
print(f"fraction of the (Dslow, Dfast) torus with weight >= 0: {nonneg / G / G:.3f}")

print("== R5: what a locked pair does with a 0.3 rad kick on the fast phase")
Kf, Ks = 0.3, 0.15
f = s = 0.0; g_, h = 0.3, 0.0
for _ in range(400):
    p1, p2 = f - 2 * s, g_ - 2 * h
    f, s = f + 0.1 - Kf * math.sin(p1), s + 0.05 + Ks * math.sin(p1)
    g_, h = g_ + 0.1 - Kf * math.sin(p2), h + 0.05 + Ks * math.sin(p2)
print(f"after 400 steps: psi error {abs(wrap((g_-2*h)-(f-2*s))):.1e}; fast-phase error {wrap(g_-f):.6f}; slow-phase error {wrap(h-s):.6f}")
print(f"predicted from the invariant Ks*f + Kf*s: fast {2*Ks*0.3/(2*Ks+Kf):.6f}, slow {Ks*0.3/(2*Ks+Kf):.6f}")

print("== R2: is 256/256 special to golden?")
WS = 0.05
def cells(states, q=16): return len({tuple(int(q * ((x % TP) / TP)) for x in st) for st in states})
for name, r in (("phi", PHI), ("sqrt2", 2 ** 0.5), ("e-1", math.e - 1), ("1.6 (=8/5)", 1.6), ("1.5 (=3/2)", 1.5), ("2 (octave)", 2.0)):
    print(f"ratio {name}: {cells([(n * WS, n * WS * r) for n in range(40000)])} of 256")

print("== R4: critical K")
print(f"(2 - phi) * 0.05 = {(2 - PHI) * 0.05:.5f}")

print("== G4 limit")
a = TP * (2 - PHI)
print(f"2 ln sin(a/2) = {2 * math.log(math.sin(a / 2)):.4f}")

print("== P-6 / G2-G3: evenness measures over EVERY count (the checker samples every 7th)")
def sorted_pts(al, n): return sorted((k * al) % 1.0 for k in range(n))
def gapratio(al, n):
    p = sorted_pts(al, n); gs = [p[i + 1] - p[i] for i in range(n - 1)] + [1 - p[-1] + p[0]]
    return max(gs) / min(gs), max(gs)
cands = {"golden 2-phi": 2 - PHI, "sqrt2-1": 2 ** 0.5 - 1, "e-2": math.e - 2, "pi-3": math.pi - 3,
         "noble 1/(2+1/phi)": 1 / (2 + 1 / PHI), "sqrt3-1": 3 ** 0.5 - 1}
for nm, al in cands.items():
    wr = max(gapratio(al, n)[0] for n in range(2, 3001))
    disp = max(n * gapratio(al, n)[1] for n in range(2, 3001))
    print(f"{nm:20s}: sup gap ratio n<=3000 (every n) {wr:.4f}; sup n*maxgap {disp:.4f}")

print("== star discrepancy N*D*_N/ln N (another 'evenness at every count')")
def stard(al, n):
    p = sorted_pts(al, n)
    return max(max((i + 1) / n - x, x - i / n) for i, x in enumerate(p))
for nm in ("golden 2-phi", "sqrt2-1", "e-2", "sqrt3-1"):
    al = cands[nm]
    vals = [n * stard(al, n) / math.log(n) for n in range(100, 6001, 1)]
    print(f"{nm:20s}: max over N in [100,6000] of N D*_N / ln N = {max(vals):.4f}")

print("== search: any alpha with sup gap ratio (n<=600) below golden's?")
gold600 = max(gapratio(2 - PHI, n)[0] for n in range(2, 601))
best = (9e9, None)
for _ in range(1500):
    al = R.uniform(0.05, 0.5)
    w = 0.0
    for n in range(2, 601):
        w = max(w, gapratio(al, n)[0])
        if w > best[0] and w > gold600: break
    if w < best[0]: best = (w, al)
print(f"golden sup to 600: {gold600:.4f}; best of 1500 random alpha: {best[0]:.4f} at alpha={best[1]:.6f}")

print("== lemniscate: is l(t)=(t,2t) self-intersecting on T2?")
pts = {}
coll = 0
for i in range(100000):
    t = TP * i / 100000
    key = (round((t % TP), 9), round((2 * t) % TP, 9))
    if key in pts: coll += 1
    pts[key] = i
print(f"repeated points of (t, 2t) mod 2pi over one period, 100000 samples: {coll}")
