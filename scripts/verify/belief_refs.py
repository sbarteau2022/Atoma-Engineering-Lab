"""Float reference for the acceptance belief (ONE_MIND.md section 3.6.2, amendment
"FEP audit against the literature", packet J-10e).

Provenance: written for this repository. The formulas are the closed forms of a Beta belief
over the acceptance a and a truncated-geometric observation N of a draft of length L
(P(N=n|a) = a^n (1-a) for n < L, a^L for n = L); they are not a fit to the fixed-point code.
Consumer: crates/om-regulator/src/belief.rs (its tests run this file).
Run: python3 -I -B scripts/verify/belief_refs.py

Reference only, outside the model boundary: math.lgamma, math.log and a float digamma
(recurrence to 8, then the asymptotic series to x^-8). Every value is a bounded claim against
Q32.31, none is bit-exact. Inputs are raw Q32.31 integers (value = raw / 2^31).

Output, one record per line:
  IG <alpha_raw> <beta_raw> <L> <I(a; N_L)>
  EN <alpha_raw> <beta_raw> <L> <E[N_L]>
  SU <alpha_raw> <beta_raw> <L> <n> <-ln P(N=n)>
"""

import math

SCALE = 2**31
PARAM_RAWS = [
    SCALE,
    (3 * SCALE) // 2,
    3 * SCALE,
    (29 * SCALE) // 4,
    20 * SCALE,
    (127 * SCALE) // 2,
    400 * SCALE,
]


def digamma(x):
    r = 0.0
    while x < 8:
        r -= 1.0 / x
        x += 1.0
    i2 = 1.0 / (x * x)
    return (
        r
        + math.log(x)
        - 0.5 / x
        - i2 * (1.0 / 12 - i2 * (1.0 / 120 - i2 * (1.0 / 252 - i2 / 240)))
    )


def lbeta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def predictive(al, be, n_max):
    out = []
    for n in range(n_max + 1):
        if n < n_max:
            out.append(math.exp(lbeta(al + n, be + 1) - lbeta(al, be)))
        else:
            out.append(math.exp(lbeta(al + n_max, be) - lbeta(al, be)))
    return out


def info_gain(al, be, length):
    if length == 0:
        return 0.0
    p = predictive(al, be, length)
    h = -sum(w * math.log(w) for w in p if w > 0)
    cond = 0.0
    for n, w in enumerate(p):
        if n < length:
            tot = digamma(al + be + n + 1)
            e = n * (digamma(al + n) - tot) + digamma(be + 1) - tot
        else:
            e = length * (digamma(al + length) - digamma(al + be + length))
        cond += w * e
    return h + cond


def expected(al, be, length):
    return sum(math.exp(lbeta(al + i, be) - lbeta(al, be)) for i in range(1, length + 1))


def main():
    for ar in PARAM_RAWS:
        for br in PARAM_RAWS:
            al, be = ar / SCALE, br / SCALE
            for length in range(0, 17):
                print(f"IG {ar} {br} {length} {info_gain(al, be, length):.15e}")
                print(f"EN {ar} {br} {length} {expected(al, be, length):.15e}")
            for length in (1, 4, 16):
                p = predictive(al, be, length)
                for n in range(length + 1):
                    # Below 2^-32 (22 nats) the fixed-point predictive has too few bits for
                    # the stated bound; such an N is not on the grid.
                    if p[n] < 2.0**-32:
                        continue
                    print(f"SU {ar} {br} {length} {n} {-math.log(p[n]):.15e}")


if __name__ == "__main__":
    main()
