#!/usr/bin/env python3
"""Q2. Second angle of the H3 direction. Reader C. numpy, seed fixed.
Evenness at EVERY count N (2..NMAX): least pairwise separation and covering radius, normalised by the flat
hexagonal references d_hex = sqrt(8 pi/(sqrt3 N)) (packing) and r_hex = sqrt(8 pi/(3 sqrt3 N)) (covering).
These are asymptotic references, not the best-known tables for each N (not available offline).
Homogeneity: is the step one fixed isometry of the sphere (angle(x_i,x_j) == angle(x_i+1,x_j+1))?
Forward-only: is point n a function of n alone (not of the total N)?
Also: G2 of tppe_formal_check.py re-run at every count (the repo checks every 7th) and against noble turns.
"""
import math
import numpy as np
PHI = (1 + 5 ** .5) / 2; GA = 2 - PHI; TAU = 2 * math.pi
RHO = 1.324717957244746  # plastic number, root of x^3 = x + 1
NMAX = 1000
rng = np.random.default_rng(7)
TEST = rng.normal(size=(30000, 3)); TEST /= np.linalg.norm(TEST, axis=1, keepdims=True)

def cyl(a1, a2, n):          # equal-area cylinder map of a torus point
    z = 1 - 2 * a2; r = np.sqrt(np.clip(1 - z * z, 0, None)); th = TAU * a1
    return np.stack([r * np.cos(th), r * np.sin(th), z], -1)
def kron(al1, al2, N):
    k = np.arange(N); return cyl((k * al1) % 1, (k * al2 + 0.5) % 1, k)
def sf(N):                   # spherical Fibonacci lattice, needs N
    k = np.arange(N); return cyl((k * GA) % 1, (2 * k + 1) / (2 * N), k)
def rot_orbit(N, tilt=1.0):  # one fixed rotation of S2 by the golden angle about an axis; start off-axis
    ax = np.array([0, math.sin(tilt), math.cos(tilt)]); x0 = np.array([1.0, 0, 0]); a = TAU * GA
    out = []; x = x0
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + math.sin(a) * Kx + (1 - math.cos(a)) * Kx @ Kx
    for _ in range(N): out.append(x); x = R @ x
    return np.array(out), ax
def ang(a, b): return np.arccos(np.clip(a @ b.T, -1, 1))

def prefix_metrics(P):       # incremental min-sep and covering for a forward sequence, every N
    N = len(P); ms = np.empty(N); cov = np.empty(N); best = np.inf
    near = np.full(len(TEST), np.inf)
    for n in range(N):
        if n: best = min(best, float(np.min(ang(P[n:n+1], P[:n]))))
        ms[n] = best
        near = np.minimum(near, np.arccos(np.clip(TEST @ P[n], -1, 1))); cov[n] = near.max()
    return ms, cov
def refs(N): return math.sqrt(8 * math.pi / (math.sqrt(3) * N)), math.sqrt(8 * math.pi / (3 * math.sqrt(3) * N))
def summarize(name, ms, cov, Ns):
    rs = [ms[N - 1] / refs(N)[0] for N in Ns]; rc = [cov[N - 1] / refs(N)[1] for N in Ns]
    print(f"  {name:34s} minsep/ref: worst {min(rs):.3f}  at N=1000 {rs[-1]:.3f} | cover/ref: worst {max(rc):.3f}  at N=1000 {rc[-1]:.3f}")
Ns = list(range(20, NMAX + 1))
print("== Evenness at every N in 20..1000 (minsep/ref: 1 is hexagonal, higher is better; cover/ref: 1 hexagonal, lower is better)")
schemes = {
  "golden az + (sqrt2-1) height": kron(GA, math.sqrt(2) - 1, NMAX),
  "golden az + 1/rho^2 height": kron(GA, 1 / RHO ** 2, NMAX),
  "golden az + (e-2) height": kron(GA, math.e - 2, NMAX),
  "R2 (1/rho, 1/rho^2)": kron(1 / RHO, 1 / RHO ** 2, NMAX),
  "golden az + slow clock 0.05/2pi": kron(GA, 0.05 / TAU, NMAX),
  "golden az + fast clock 0.1/2pi": kron(GA, 0.1 / TAU, NMAX),
  "golden az + golden height (dependent)": kron(GA, PHI - 1, NMAX),
  "iid uniform": TEST[:0] if False else (lambda X: X / np.linalg.norm(X, axis=1, keepdims=True))(np.random.default_rng(11).normal(size=(NMAX, 3))),
  "SF(N=1000) used as a prefix": sf(NMAX),
}
for name, P in schemes.items():
    ms, cov = prefix_metrics(P); summarize(name, ms, cov, Ns)
P, ax = rot_orbit(NMAX); ms, cov = prefix_metrics(P); summarize("one SO(3) rotation (golden angle)", ms, cov, Ns)
print(f"    its orbit: angle to the axis, std over 1000 steps = {np.std(P @ ax):.2e} (a circle); covering at N=1000 = {cov[-1]:.3f} rad")
# SF re-laid for every N (needs N in advance)
print("  SF(N) re-laid for each N (N known):", end=" ")
rs, rc = [], []
for N in Ns:
    Q = sf(N); A = ang(Q, Q); np.fill_diagonal(A, np.inf); rs.append(A.min() / refs(N)[0])
    if N % 10 == 0: rc.append((np.arccos(np.clip(TEST @ Q.T, -1, 1)).min(1).max()) / refs(N)[1])
print(f"minsep/ref worst {min(rs):.3f} at N=1000 {rs[-1]:.3f} | cover/ref worst {max(rc):.3f} (every 10th N) at N=1000 {rc[-1]:.3f}")

print("\n== Forward-only cost of SF: what changes when N -> N+1, and a fixed-N0 design used early")
d = [float(np.mean(np.arccos(np.clip(np.sum(sf(N)[:N] * sf(N + 1)[:N], 1), -1, 1)))) for N in (100, 500, 999)]
print(f"  mean move of the existing points when one is added: N=100 {d[0]:.4f}, 500 {d[1]:.4f}, 999 {d[2]:.4f} rad "
      f"(spacing ref there {refs(100)[0]:.4f}, {refs(500)[0]:.4f}, {refs(999)[0]:.4f})")
ms, cov = prefix_metrics(sf(NMAX))
for n in (100, 500):
    print(f"  SF(1000) prefix of {n}: cover {cov[n-1]:.3f} rad = {cov[n-1]/refs(n)[1]:.2f} x ref (all in a cap z >= {1 - 2*n/1000:.2f})")

print("\n== Homogeneity: is the step a fixed isometry? max |angle(x_i,x_j) - angle(x_i+1,x_j+1)| over i,j < 300")
for name, P in list(schemes.items())[:5] + [("one SO(3) rotation", rot_orbit(301)[0])]:
    A = ang(P[:300], P[:300]); B = ang(P[1:301], P[1:301]); print(f"  {name:34s} {np.max(np.abs(A - B)):.3e}")

print("\n== G2 re-run at every count 2..3000 (repo checks n = 2, 9, 16, ... only); worst largest/smallest gap")
def worst(turn, upto=3000, step=1):
    w = 0.0; wn = None
    for n in range(2, upto + 1, step):
        p = np.sort((np.arange(n) * turn) % 1.0); g = np.diff(np.append(p, p[0] + 1))
        v = g.max() / g.min()
        if v > w: w, wn = v, n
    return w, wn
for name, t in [("golden 2-phi", GA), ("noble [0;3,1,1,..]", 1 / (3 + 1 / PHI)), ("noble [0;2,2,1,1,..]", 1 / (2 + 1 / (2 + 1 / PHI))),
                ("sqrt2-1", math.sqrt(2) - 1), ("1/rho", 1 / RHO)]:
    w1, n1 = worst(t); w7, _ = worst(t, step=7)
    print(f"  {name:22s} every count: {w1:.4f} (at n={n1}); every 7th: {w7:.4f}")
print(f"  phi^2 = {PHI**2:.4f}")
