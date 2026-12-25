#!/usr/bin/env python3
"""Channel spacing for TPPE: golden ratio between channels against the source's ladder on base 10,000.

Provenance: written in this repository (2026-12-24, thread "Research and redesign the toroidal kernel"). Standard
library only, f64, seed 20261224. Tests the proposal T-R of ONE_MIND 3.7.13 P-7. No model, no weights.

CRITERION, written and committed before the first run (ONE_MIND 3.7.13 P-8):
  Task. Each of L positions gets an address of K channels; a channel is a locked 2:1 clock (slow phase n*w_k,
  fast phase 2*n*w_k). A query is the address of a true position with independent Gaussian phase noise of
  sigma rad on every phase. It is decoded to the position whose address is nearest in the torus chord distance
  sum_k (1-cos ds_k) + (1-cos df_k). Reported: share decoded exactly, and mean |decoded - true|.
  Arms, equal K and equal top slow rate w0:
    LADDER  w_k = w0 * 10000^(-k/K)      (the source's ladder, S-2)
    GOLDEN  w_k = w0 * phi^(-k)          (T-R)
  Grid. L = 2048; K in {2, 4, 8}; w0 in {0.05 (the source's slow rate), 1.0 (control for the top rate)};
  sigma in {0.1, 0.3}; 400 queries per cell, the same true positions and the same noise draws for both arms.
  Verdict, on mean |error| (lower is better), counted over the 12 cells:
    GOLDEN HOLDS      golden is lower in at least 9 of 12
    LADDER HOLDS      ladder is lower in at least 9 of 12
    MIXED             anything else; then report by K, w0 and sigma where each wins
  A cell where the two differ by less than 5 percent of the larger counts for neither.
  Prediction (author's, recorded before the run): GOLDEN lower at K = 2 and K = 4; at K = 8 golden's slowest
  channel has rate w0/29, its span is far short of the ladder's, and the ladder is expected level or better.
  Overall expected verdict: MIXED.
  Kill line for T-R as a replacement of the ladder: LADDER HOLDS.
"""
import math, random, sys

PHI = (1 + 5 ** 0.5) / 2
L, NQ = 2048, 400

def rates(arm, k, w0):
    return [w0 * (10000.0 ** (-i / k) if arm == "LADDER" else PHI ** (-i)) for i in range(k)]

def table(ws):
    cs = []
    for n in range(L):
        row = []
        for w in ws:
            row += [math.cos(n * w), math.sin(n * w), math.cos(2 * n * w), math.sin(2 * n * w)]
        cs.append(row)
    return cs

def decode(tab, q):
    best, bi = -1e9, -1
    for n, row in enumerate(tab):
        s = 0.0
        for a, b in zip(row, q):
            s += a * b                    # sum of cos(differences); largest = nearest in chord distance
        if s > best: best, bi = s, n
    return bi

def cell(k, w0, sigma, seed):
    out = {}
    for arm in ("LADDER", "GOLDEN"):
        ws = rates(arm, k, w0); tab = table(ws); r = random.Random(seed)   # same draws for both arms
        exact = 0; err = 0
        for _ in range(NQ):
            t = r.randrange(L); q = []
            for w in ws:
                s = t * w + r.gauss(0, sigma); f = 2 * t * w + r.gauss(0, sigma)
                q += [math.cos(s), math.sin(s), math.cos(f), math.sin(f)]
            d = decode(tab, q); exact += d == t; err += abs(d - t)
        out[arm] = (exact / NQ, err / NQ)
    return out

wins = {"LADDER": 0, "GOLDEN": 0, "neither": 0}
print(f"L={L} queries/cell={NQ}  columns: exact share, mean |error|")
i = 0
for w0 in (0.05, 1.0):
    for k in (2, 4, 8):
        for sigma in (0.1, 0.3):
            i += 1
            o = cell(k, w0, sigma, 20261224 + i)
            a, b = o["LADDER"][1], o["GOLDEN"][1]
            w = "neither" if abs(a - b) < 0.05 * max(a, b, 1e-12) else ("GOLDEN" if b < a else "LADDER")
            if a == b == 0: w = "neither"
            wins[w] += 1
            print(f"w0={w0:<5} K={k} sigma={sigma}  LADDER {o['LADDER'][0]:.3f} {a:9.3f}   GOLDEN {o['GOLDEN'][0]:.3f} {b:9.3f}   lower: {w}")
v = "GOLDEN HOLDS" if wins["GOLDEN"] >= 9 else "LADDER HOLDS" if wins["LADDER"] >= 9 else "MIXED"
print(f"\ncells won: golden {wins['GOLDEN']}, ladder {wins['LADDER']}, neither {wins['neither']} of 12\nVERDICT: {v}")
