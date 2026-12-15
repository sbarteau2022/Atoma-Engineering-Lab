"""Float reference for ONE_MIND.md section 3.6.2 (4), packet J-10b.

Provenance: written for this repository. The formulas are the section's, not a fit to the
fixed-point code. Consumer: crates/om-regulator/src/epistemic.rs (its tests run this file).
Run: python3 -I -B scripts/verify/epistemic_refs.py

Reference only, outside the model boundary. It uses math.log and real powers. Every printed
value is a bounded claim against Q32.31, none is bit-exact. The grid below is the committed
grid: each input is a raw Q32.31 integer (value = raw / 2^31), so the fixed-point path and
this script see the same argument.

Output, one record per line:
  LN <raw> <ln>
  IL <acceptance_raw> <L> <predictive_variance_raw> <I_L>
I_0 is 0. I_L is non-decreasing in L on this grid.
"""

import math
import sys

SCALE = 2**31

# Powers of two from 2^-20 to 2^12, and the eighths from 1/8 to 4.
LN_RAWS = sorted(
    {1 << (k + 31) for k in range(-20, 13)} | {(n * SCALE) // 8 for n in range(1, 33)}
)
ACCEPTANCE_RAWS = [
    SCALE // 20,
    SCALE // 10,
    SCALE // 4,
    SCALE // 2,
    (3 * SCALE) // 4,
    (9 * SCALE) // 10,
    (19 * SCALE) // 20,
]
LENGTHS = range(0, 17)
VARIANCE_RAWS = [SCALE // 100, SCALE // 10, SCALE]


def q(raw):
    return raw / SCALE


def j_l(a, length):
    """J_L(a) = (1 - a^L) / (a (1 - a)^2). L = 0 is no trial."""
    if length == 0:
        return 0.0
    return (1.0 - a**length) / (a * (1.0 - a) ** 2)


def i_l(a, length, predictive):
    """I_L = 1/2 ln(1 + P^- J_L(a)). I_0 = 0."""
    if length == 0:
        return 0.0
    return 0.5 * math.log(1.0 + predictive * j_l(a, length))


def main():
    previous = None
    for raw in LN_RAWS:
        if raw <= 0:
            sys.exit("epistemic_refs: a non-positive raw is on the ln grid")
        value = math.log(q(raw))
        if previous is not None and value < previous:
            sys.exit("epistemic_refs: ln fell on an increasing grid")
        previous = value
        print(f"LN {raw} {value:.17g}")
    for a_raw in ACCEPTANCE_RAWS:
        for p_raw in VARIANCE_RAWS:
            last = None
            for length in LENGTHS:
                value = i_l(q(a_raw), length, q(p_raw))
                if length == 0 and value != 0.0:
                    sys.exit("epistemic_refs: I_0 is not 0")
                if last is not None and value < last:
                    sys.exit(
                        f"epistemic_refs: I fell in L at a={a_raw} P={p_raw} L={length}"
                    )
                last = value
                print(f"IL {a_raw} {length} {p_raw} {value:.17g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
