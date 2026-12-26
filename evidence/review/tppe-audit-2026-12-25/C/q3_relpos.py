#!/usr/bin/env python3
"""Q3. Content-set start or position-only start; does relative-position invariance survive on H3?
Reader C. numpy, seed fixed. Points on the upper sheet x = (cosh u, sinh u * d), d on S2.
cosh d_H(x, y) = x0 y0 - x.y (spatial). For each scheme, a fixed content pair (a, b) and offset k:
  pos-spread  = max - min over absolute position i of d_H(x_i(a), x_{i+k}(b))  (0 = relative invariance)
  cont-spread = max - min over 20 content pairs at fixed i, k                   (0 = content-blind)
"""
import math
import numpy as np
PHI = (1 + 5 ** .5) / 2; GA = 2 - PHI; TAU = 2 * math.pi
rng = np.random.default_rng(3)
C = 20
cdir = rng.normal(size=(C, 3)); cdir /= np.linalg.norm(cdir, axis=1, keepdims=True)
camp = rng.uniform(0.3, 2.0, C)
def Rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def sheet(u, d): return np.concatenate([[math.cosh(u)], math.sinh(u) * d])
def dH(x, y): return math.acosh(max(1.0, x[0] * y[0] - x[1:] @ y[1:]))
def law(i):  # the source's radial law shape, locked clock 0.1/0.05 rad, start 0, span 1 (illustrative)
    w = (0.1 * i + 0.05 * i) / TAU; return 0.35 * w + 0.65 * math.log1p(w)
def boost_z(t):  # Lorentz boost along the z axis of R^{3,1}, coordinates (x0, x, y, z)
    B = np.eye(4); B[0, 0] = B[3, 3] = math.cosh(t); B[0, 3] = B[3, 0] = math.sinh(t); return B
def rot4(a): M = np.eye(4); M[1:, 1:] = Rz(a); return M
G = boost_z(0.05) @ rot4(TAU * GA)  # loxodromic isometry: same map every step
RHO = 1.324717957244746
def kron_dir(i, c):  # Q2's forward-only even filling, content shifts the torus point
    a1 = (i * GA + c * 0.137) % 1; a2 = (i * (math.sqrt(2) - 1) + c * 0.291 + 0.5) % 1
    z = 1 - 2 * a2; r = math.sqrt(max(0, 1 - z * z)); return np.array([r * math.cos(TAU * a1), r * math.sin(TAU * a1), z])
D0 = np.array([0.6, 0.0, 0.8])
S = {
 "A radius by position law, position-only start": lambda i, c: sheet(law(i), Rz(TAU * GA * i) @ D0),
 "B radius by position law, content start":       lambda i, c: sheet(law(i), Rz(TAU * GA * i) @ cdir[c]),
 "C radius = content amplitude, content start":   lambda i, c: sheet(camp[c], Rz(TAU * GA * i) @ cdir[c]),
 "D fixed radius 1, position-only start":         lambda i, c: sheet(1.0, Rz(TAU * GA * i) @ D0),
 "E loxodromic g^i applied to content start":     lambda i, c: np.linalg.matrix_power(G, i) @ sheet(camp[c], cdir[c]),
 "F Q2 even filling (Kronecker), content shift":  lambda i, c: sheet(1.0, kron_dir(i, c)),
 "G content start, radius = content + 0.01*i":    lambda i, c: sheet(camp[c] + 0.01 * i, Rz(TAU * GA * i) @ cdir[c]),
}
for name, f in S.items():
    out = []
    for k in (1, 5, 20):
        ds = [dH(f(i, 0), f(i + k, 1)) for i in range(0, 200)]
        dc = [dH(f(50, a), f(50 + k, (a + 1) % C)) for a in range(C)]
        out.append(f"k={k}: pos-spread {max(ds)-min(ds):.2e} cont-spread {max(dc)-min(dc):.2e}")
    print(f"{name:48s} " + " | ".join(out))
# E: check it really is an isometry of the sheet (Lorentz form preserved) and that its orbit leaves every ball
J = np.diag([1, -1, -1, -1.0])
print("\nloxodromic g: max |g^T J g - J| =", f"{np.max(np.abs(G.T @ J @ G - J)):.2e}",
      "; distance from origin of g^i x0 at i=0,100,400:", [round(dH(sheet(0, D0), np.linalg.matrix_power(G, i) @ sheet(0.5, D0)), 3) for i in (0, 100, 400)])
dirs = [np.linalg.matrix_power(G, i) @ sheet(0.5, cdir[0]) for i in (200, 400, 800)]
dirs = [v[1:] / np.linalg.norm(v[1:]) for v in dirs]
print("  its directions from the origin at i=200,400,800 (z component, -> the fixed boundary point):", [round(float(v[2]), 4) for v in dirs])
# Stationary Gram => circle: a unit-vector sequence in R3 whose pairwise angles depend only on the offset
P = np.array([kron_dir(i, 0) for i in range(400)]); A = P @ P.T
print("\nQ2 even filling: angle Gram matrix Toeplitz? max |A[i,i+k] - A[0,k]| over i<300, k<100 =",
      f"{max(abs(A[i, i+k] - A[0, k]) for i in range(300) for k in range(100)):.3f}")
