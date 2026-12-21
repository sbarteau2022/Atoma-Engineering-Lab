"""Value-of-information calibration of beta for the draft-length decision (ONE_MIND.md
section 6, PR-REG-ACT-1, parameter amendment draft of 2026-12-21; section 3.6.2 (3)).

Provenance: written for this repository, 2026-12-21. Reads the frozen reader's output of
PR-SPEC-S1 (evidence/m1/spec-s1/summary.txt, ledger R-042) directly; nothing is transcribed.

What it computes. The unit of cost is one single decode step of the run machine and
checkpoint (PR-REG-ACT-1 P2). A draft of L tokens costs T(L) = c(1 + L) steps, the "cost"
column of R-042 at arm full (the pass plus the excess of the step after it); T(0) = 1. It emits
1 + N tokens, N truncated-geometric in the acceptance a (POSTULATE G). The belief over a is
Beta(alpha, beta_b). For each option L:
  I(L)  = I(a; N_L), nats (the novelty term of the objective);
  dV(L) = V(b) - E_N[V(b after N)], where V(b) is the expected excess cost per token of the
          belief's cost-only choice over the choice made knowing a (one-step value of
          information);
  S(L)  = K * dV(L) * tokens per step of the cost-only choice, the steps that information
          saves over the belief's memory, K = 1 / (1 - lambda) = 1 / rho_slow = 50 draft steps.
beta* = max over L of I(L) / S(L) at the prior Beta(1, 1): the smallest beta at which no
option's information is credited with more steps of time than its value at the state every
stream starts in. Options with S(L) = 0 are skipped; if every option has S = 0, beta* is
infinite (information has no value there and the cost-only arm is the rule).

It then prints, for a set of belief states, the cost-only choice and the choice of
g = (beta* T - I) / (1 + E[N]) with E[N] the posterior expected count, with each choice's
expected steps per token. Only the row counts R-042 sat are options (L = 1, 3, 7, 15).

Reference only: a midpoint grid of 4000 cells on (0, 1), stdlib math. Not bit-exact; the
amendment quotes beta* to two significant figures.
Run: python3 -I -B scripts/verify/beta_voi.py [summary.txt] [context]
"""

import math
import re
import sys

K = 50.0
CELLS = 4000
GRID = [(i + 0.5) / CELLS for i in range(CELLS)]


def read_table(path, context):
    table = {}
    ckpt = None
    pat = re.compile(r"P=(\d+)\s+M=(\d+)\s+full: .* cost\s+([0-9.]+)\s+pays above")
    with open(path) as f:
        for line in f:
            m = re.match(r"checkpoint (\w+):", line)
            if m:
                ckpt = m.group(1)
                table[ckpt] = {0: 1.0}
                continue
            m = pat.search(line)
            if m and int(m.group(1)) == context:
                table[ckpt][int(m.group(2)) - 1] = float(m.group(3))
    for ckpt, t in table.items():
        if sorted(t) != [0, 1, 3, 7, 15]:
            raise SystemExit(f"beta_voi: checkpoint {ckpt} at P={context} has rows {sorted(t)}")
    return table


def weights(alpha, beta_b):
    lb = math.lgamma(alpha) + math.lgamma(beta_b) - math.lgamma(alpha + beta_b)
    w = [math.exp((alpha - 1) * math.log(a) + (beta_b - 1) * math.log1p(-a) - lb) for a in GRID]
    s = sum(w)
    return [x / s for x in w]


def en_a(L, a):
    return sum(a**i for i in range(1, L + 1))


def p_n(L, a):
    return [a**n * (1 - a) for n in range(L)] + [a**L]


def xlogx(p):
    return p * math.log(p) if p > 0 else 0.0


def info(L, w):
    if L == 0:
        return 0.0
    pm = [0.0] * (L + 1)
    hc = 0.0
    for wi, a in zip(w, GRID):
        ps = p_n(L, a)
        for n, p in enumerate(ps):
            pm[n] += wi * p
        hc -= wi * sum(xlogx(p) for p in ps)
    return -sum(xlogx(p) for p in pm) - hc


def posterior_en(L, w):
    return sum(wi * en_a(L, a) for wi, a in zip(w, GRID))


def cost_only(T, w):
    return min(sorted(T), key=lambda L: T[L] / (1 + posterior_en(L, w)))


def V(T, alpha, beta_b):
    w = weights(alpha, beta_b)
    lh = cost_only(T, w)
    ex = 0.0
    for wi, a in zip(w, GRID):
        r = {L: T[L] / (1 + en_a(L, a)) for L in T}
        ex += wi * (r[lh] - min(r.values()))
    return ex, lh, 1 + posterior_en(lh, w)


def dV(T, L, alpha, beta_b):
    v0 = V(T, alpha, beta_b)[0]
    w = weights(alpha, beta_b)
    pm = [sum(wi * p_n(L, a)[n] for wi, a in zip(w, GRID)) for n in range(L + 1)]
    v1 = sum(pm[n] * V(T, alpha + n, beta_b + (1 if n < L else 0))[0] for n in range(L + 1))
    return v0 - v1


def steps_per_token(T, L, w):
    return sum(wi * T[L] / (1 + en_a(L, a)) for wi, a in zip(w, GRID))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "evidence/m1/spec-s1/summary.txt"
    context = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    for ckpt, T in read_table(path, context).items():
        _, _, tok = V(T, 1.0, 1.0)
        w0 = weights(1.0, 1.0)
        best = 0.0
        for L in (1, 3, 7, 15):
            i, d = info(L, w0), dV(T, L, 1.0, 1.0)
            s = K * d * tok
            ratio = i / s if s > 1e-12 else math.inf
            print(f"{ckpt} P={context} prior L={L:2d} I={i:.4f} dV={d:.5f} S={s:.4f} I/S={ratio:.4g}")
            if s > 1e-12:
                best = max(best, ratio)
        beta = best if best > 0 else math.inf
        print(f"{ckpt} P={context} beta* = {beta:.4g} nats per single step")
        for ab in [(1, 1), (2, 2), (1, 4), (4, 1), (8, 2), (20, 5), (2, 8), (30, 30)]:
            w = weights(*ab)
            lc = cost_only(T, w)
            if math.isinf(beta):
                le = lc
            else:
                le = min(
                    sorted(T),
                    key=lambda L: (beta * T[L] - info(L, w)) / (1 + posterior_en(L, w)),
                )
            print(
                f"{ckpt} P={context} Beta{ab}: cost-only L={lc} "
                f"({steps_per_token(T, lc, w):.3f} steps/token), "
                f"EFE L={le} ({steps_per_token(T, le, w):.3f})"
            )


if __name__ == "__main__":
    main()
