#!/usr/bin/env python3
"""Q1. Within-channel lock ratio and between-channel spacing. Reader C, adversarial audit. numpy, seeds fixed.
Part A: a coupling must be a function on the torus -> only integer Fourier modes -> only rational locks.
Part B: replicate P-8 exactly (same random draws as scripts/verify/tppe_channel_spacing.py), then sweep the
        common ratio r of the geometric family w_k = w0 r^-k (golden r=phi and ladder r=10000^(1/K) are both
        members) and report the best r per cell, where phi ranks, and whether a span rule predicts the winner.
"""
import math, random
import numpy as np
PHI = (1 + 5 ** 0.5) / 2
TAU = 2 * math.pi

print("== Part A: is a golden (irrational) lock even definable on the torus?")
# coupling term sin(th_f - c*th_s) must be unchanged when th_s -> th_s + 2pi (same point of T2)
rng = np.random.default_rng(1)
tf, ts = rng.uniform(0, TAU, 1000), rng.uniform(0, TAU, 1000)
for c in (1.0, 2.0, 3.0, PHI):
    jump = np.max(np.abs(np.sin(tf - c * ts) - np.sin(tf - c * (ts + TAU))))
    print(f"  c={c:.6f}: max change of sin(th_f - c th_s) under th_s -> th_s+2pi = {jump:.3e}")
# lock exists for m:1 for any integer m with the coded form; error decay test
def locked_err(m, K=0.6, steps=400, e0=0.3, wf=0.1, ws=0.05):
    Kf, Ks = 0.4, 0.1
    f, s = e0, 0.0
    for _ in range(steps):
        psi = f - m * s
        f, s = f + m * ws - Kf * math.sin(psi), s + ws + Ks * math.sin(psi)
    psi = (f - m * s + math.pi) % TAU - math.pi
    return psi
for m in (2, 3, 5):
    print(f"  m={m}:1 lock, 0.3 rad error on fast phase -> lock error after 400 steps {locked_err(m):.2e}")

print("\n== Part B: replicate P-8 with its own draws, then sweep the ratio r")
L, NQ = 2048, 400
n = np.arange(L)
def table(ws):
    cols = []
    for w in ws:
        cols += [np.cos(n * w), np.sin(n * w), np.cos(2 * n * w), np.sin(2 * n * w)]
    return np.stack(cols, 1)
def queries(ws, seed):
    r = random.Random(seed); T = []; Q = []
    for _ in range(NQ):
        t = r.randrange(L); q = []
        for w in ws:
            s = t * w + r.gauss(0, sigma); f = 2 * t * w + r.gauss(0, sigma)
            q += [math.cos(s), math.sin(s), math.cos(f), math.sin(f)]
        T.append(t); Q.append(q)
    return np.array(T), np.array(Q)
def run(ws, seed):
    T, Q = queries(ws, seed)
    d = np.argmax(Q @ table(ws).T, 1)
    return float(np.mean(d == T)), float(np.mean(np.abs(d - T)))
rgrid = np.exp(np.linspace(np.log(1.1), np.log(120), 60))
i = 0; rows = []
for w0 in (0.05, 1.0):
    for K in (2, 4, 8):
        for sigma in (0.1, 0.3):
            i += 1; seed = 20261224 + i
            lad = 10000 ** (1 / K)
            eL = run([w0 * lad ** -k for k in range(K)], seed)
            eG = run([w0 * PHI ** -k for k in range(K)], seed)
            sweep = [(r, run([w0 * r ** -k for k in range(K)], seed)[1]) for r in rgrid]
            rb, eb = min(sweep, key=lambda x: x[1])
            thr = max(1.05 * eb, eb + 0.5)
            near = [r for r, e in sweep if e <= thr]
            better_than_phi = sum(1 for r, e in sweep if e < eG[1])
            # span rule: slowest channel must not wrap inside L: w0 r^-(K-1) L <= 2pi
            spanG = 2 * math.pi / (w0 * PHI ** -(K - 1)); spanL = 2 * math.pi / (w0 * lad ** -(K - 1))
            print(f"w0={w0:<4} K={K} s={sigma}: LADDER(r={lad:7.2f}) {eL[0]:.3f} {eL[1]:8.3f} | GOLDEN {eG[0]:.3f} {eG[1]:8.3f} | "
                  f"best r={rb:6.2f} err {eb:7.3f}; {len(near)}/60 grid r near-best; phi near-best: {eG[1] <= thr}; grid r beating phi {better_than_phi}/60 | slowest period G {spanG:9.0f} L {spanL:11.0f} vs L=2048")
            rows.append((w0, K, sigma, eL[1], eG[1], rb, eG[1] <= thr, better_than_phi, spanG))
inband = sum(1 for r in rows if r[6])
print(f"\ncells where phi is within the near-best band: {inband} of 12")
print("cells where golden's slowest channel wraps inside L (period < 2048):",
      sum(1 for r in rows if r[8] < 2048), "; golden lower in those:", sum(1 for r in rows if r[8] < 2048 and r[4] < r[3]))
print("cells where golden's slowest period >= 2048:", sum(1 for r in rows if r[8] >= 2048),
      "; golden lower in those:", sum(1 for r in rows if r[8] >= 2048 and r[4] < r[3]))
print("\nLadder ratios 10000^(1/K):", {K: round(10000 ** (1 / K), 6) for K in (2, 4, 8)},
      "-> integer ratio at K=2,4: the slow phases lie on a CLOSED curve of T^K (rational slope), period",
      {K: round(TAU / (0.05 * 10000 ** (-(K - 1) / K))) for K in (2, 4)}, "positions at w0=0.05")
