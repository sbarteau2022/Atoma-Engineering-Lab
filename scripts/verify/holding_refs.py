"""60-digit decimal references for the holding governor (ONE_MIND.md section 3.7.8, packet J-8).

Provenance: written for this repository (packet J-8). The formulas are those of
evidence/intake/owner-papers/SUPERPOSITION_HOLDING.md: Proposition 1 (the bound e - 1),
section 3.1 (rho* = p/(p+1), p = (q + sqrt(q^2 + 4q))/2) and section 7 (the wall-clock leak
(1 - rho)^(dt/tau), tau = 60 s). Consumer: crates/om-regulator/tests/holding.rs, whose
constants REF_* are this script's output; the tests assert the Q32.31 path against them
within a stated number of ulps. Run: python3 -B this_file.

Reference only, outside the model boundary. Standard library decimal at 60 digits; no float.
The fixed-point path is the Rust one; these numbers bound it, they are not bit-exact with it.
"""
from decimal import Decimal, getcontext

getcontext().prec = 60
SCALE = Decimal(2) ** 31

# The governor's two leaks as raw Q32.31 integers (holding.rs RHO_SLOW, RHO_FAST).
RHO_RAW = {"slow": 42_949_673, "fast": 214_748_365}


def raw(x):
    """The real x in raw Q32.31 units, 60 digits."""
    return x * SCALE


def main():
    e = Decimal(1).exp()
    print("e_minus_one_raw", raw(e - 1))
    for name, r in RHO_RAW.items():
        keep = 1 - Decimal(r) / SCALE
        # (1 - rho)^(1/60): the per-second leak of one 60 s step.
        root = (keep.ln() / 60).exp()
        print(name, "keep_raw", raw(keep), "root60_raw", raw(root))
    for q in ("0.00001", "0.00004", "0.0004", "0.004", "0.04"):
        qd = Decimal(q)
        p = (qd + (qd * qd + 4 * qd).sqrt()) / 2
        print("kalman q", q, "rho_raw", raw(p / (p + 1)))
    # Packet J-10c: sqrt(drafted) for the drift increment, as a real square root.
    # The fixed-point path uses an integer isqrt and is bounded by one ulp of this.
    for n in range(1, 17):
        print("sqrt_drafted", n, "raw", raw(Decimal(n).sqrt()))


if __name__ == "__main__":
    main()
