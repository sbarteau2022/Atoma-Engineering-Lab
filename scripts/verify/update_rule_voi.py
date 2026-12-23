"""Model prediction for the regulator's update rule (ONE_MIND.md section 3.6.3, packet J-11
draft of 2026-12-23; draft preregistration PR-REG-LEARN-1).

Provenance: written for this repository, 2026-12-23. Reads the frozen reader's output of
PR-SPEC-S1 (evidence/m1/spec-s1/summary.txt, ledger R-042) through beta_voi.read_table; no cost
is transcribed. Float, report only: nothing here is a measurement of a served run, and nothing
in the build reads it. It states what the rule is predicted to change, so that the
preregistration can name a threshold before any run.

What it computes. A sequence of streams, each with its own acceptance level drawn from a stated
population. Each step the controller picks the draft length L in {0, 1, 3, 7, 15} by the frozen
objective g = (beta * T(L) - I(L)) / (1 + E[N_L]) with beta = 0.148 (PR-REG-ACT-1, 8-bit), draws
N from POSTULATE G at the stream's true level, and pays T(L) single steps for 1 + N tokens.

Arms.
  W  history withheld: every stream starts from Beta(1, 1), leak rho = 0.02. This is the
     build on main at eddd0bc5.
  H  the update rule: a population belief per key that survives Release (raw counts of each
     stream added at its Release, after one leak of 0.02 toward Beta(1, 1)); a candidate is
     (carry n, leak rho), n in {0, 4, 16, 64} pseudo-counts of the population belief a new
     stream starts from and leaks toward, rho in {0, 0.02, 0.10}; every candidate is stepped on
     every observation and its one-step surprise -ln P(N) is summed; the candidate with the
     least summed surprise acts (ties to the earliest, and candidate (0, 0.02) is arm W).

Run: python3 -I -B scripts/verify/update_rule_voi.py [summary.txt] [context] [streams] [seeds]
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from beta_voi import read_table  # noqa: E402

BETA = 0.148
OPTIONS = [0, 1, 3, 7, 15]
CANDIDATES = [(n, r) for n in (0, 4, 16, 64) for r in (0.0, 0.02, 0.10)]
WITHHELD = CANDIDATES.index((0, 0.02))
POPULATION_KEEP = 0.98


def digamma(x):
    r = 0.0
    while x < 8.0:
        r -= 1.0 / x
        x += 1.0
    f = 1.0 / (x * x)
    return r + math.log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f / 252))


def betaln(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def predictive(a, b, L):
    base = betaln(a, b)
    return [math.exp((betaln(a + n, b + 1) if n < L else betaln(a + L, b)) - base) for n in range(L + 1)]


def info(a, b, L):
    if L == 0:
        return 0.0
    total = 0.0
    for n, p in enumerate(predictive(a, b, L)):
        if p <= 0.0:
            continue
        f = 1.0 if n < L else 0.0
        an, bn = a + n, b + f
        e = n * (digamma(an) - digamma(an + bn))
        if f:
            e += digamma(bn) - digamma(an + bn)
        total += p * (e - math.log(p))
    return max(total, 0.0)


def expected_accepted(a, b, L):
    s, t = 0.0, 1.0
    for i in range(L):
        t *= (a + i) / (a + b + i)
        s += t
    return s


def chooser(T):
    cache = {}

    def choose(a, b):
        k = (round(a, 2), round(b, 2))
        if k not in cache:
            cache[k] = min(OPTIONS, key=lambda L: (BETA * T[L] - info(a, b, L)) / (1 + expected_accepted(a, b, L)))
        return cache[k]

    return choose


def prior(A, B, n):
    total = A + B - 2.0
    tau = 0.0 if total <= 0.0 or n == 0 else min(1.0, n / total)
    return 1.0 + tau * (A - 1.0), 1.0 + tau * (B - 1.0)


def run(T, choose, levels, tokens, arm, rng):
    A = B = 1.0
    summed = [0.0] * len(CANDIDATES)
    steps, emitted, acting = 0.0, 0, WITHHELD
    for level in levels:
        priors = [prior(A, B, n) for n, _ in CANDIDATES]
        beliefs = [list(p) for p in priors]
        S = F = 0.0
        t = 0
        while t < tokens:
            if arm == "H":
                acting = min(range(len(CANDIDATES)), key=lambda j: summed[j])
            room = tokens - t - 1
            L = max(x for x in OPTIONS if x <= min(choose(*beliefs[acting]), room))
            N = 0
            while N < L and rng.random() < level:
                N += 1
            steps += T[L]
            t += 1 + N
            emitted += 1 + N
            if L == 0:
                continue
            f = 1.0 if N < L else 0.0
            S += N
            F += f
            for j, (_, rho) in enumerate(CANDIDATES):
                a, b = beliefs[j]
                summed[j] -= math.log(max(predictive(a, b, L)[N], 1e-300))
                a0, b0 = priors[j]
                beliefs[j] = [a0 + (1 - rho) * (a - a0) + N, b0 + (1 - rho) * (b - b0) + f]
        A = 1.0 + POPULATION_KEEP * (A - 1.0) + S
        B = 1.0 + POPULATION_KEEP * (B - 1.0) + F
    return steps / emitted, CANDIDATES[acting]


SCENARIOS = [
    ("good lane, a ~ Beta(16, 4)", lambda r, n: [r.betavariate(16, 4) for _ in range(n)]),
    ("poor lane, a ~ Beta(6, 14)", lambda r, n: [r.betavariate(6, 14) for _ in range(n)]),
    ("mixed lanes, a ~ Beta(1.1, 0.9)", lambda r, n: [r.betavariate(1.1, 0.9) for _ in range(n)]),
    (
        "shift, Beta(6, 14) then Beta(16, 4)",
        lambda r, n: [r.betavariate(6, 14) for _ in range(n // 2)] + [r.betavariate(16, 4) for _ in range(n - n // 2)],
    ),
]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "evidence/m1/spec-s1/summary.txt"
    context = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    streams = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    T = read_table(path, context)["8bit"]
    choose = chooser(T)
    print(f"8bit P={context} T={T} beta={BETA} streams={streams} seeds={seeds}; steps per token, lower is better")
    for tokens in (32, 128):
        for name, gen in SCENARIOS:
            res = {}
            for arm in ("W", "H"):
                vals = []
                for s in range(seeds):
                    levels = gen(random.Random(s), streams)
                    v, last = run(T, choose, levels, tokens, arm, random.Random(1000 + s))
                    vals.append(v)
                res[arm] = (sum(vals) / len(vals), min(vals), max(vals), last)
            w, h = res["W"], res["H"]
            print(
                f"{name:36s} tokens/stream={tokens:3d} W={w[0]:.3f} [{w[1]:.3f},{w[2]:.3f}] "
                f"H={h[0]:.3f} [{h[1]:.3f},{h[2]:.3f}] change={100 * (h[0] / w[0] - 1):+.1f}% acting at end (carry, rho)={h[3]}"
            )
    print("never draft = 1.000 steps per token")


if __name__ == "__main__":
    main()
