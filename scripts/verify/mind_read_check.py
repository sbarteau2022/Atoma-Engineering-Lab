#!/usr/bin/env python3
# Provenance: written in this repository for packet T-6 / V2-2 (ONE_MIND.md
# §3.7.10 and PR-DECOUPLE-1), 2026-12-15. Not a port.
"""The mind-read operator (§3.7.10 part 2) as a reference at 60-digit decimal.

The operator is `y = softmax(top_K(h · K^T / sqrt(d))) · V`, with `K, V ∈ R^{A × d}`,
soft top-K (indices outside the top K get weight 0), the softmax temperature
fixed at `sqrt(d)`. No fit: the caller supplies `K` and `V` as read from the
teacher's checkpoint or minted by T-3's distillation protocol.

This script produces the pinned reference vectors at `scripts/verify/mind_read_vectors.txt`
and the SHA-256 at `scripts/verify/mind_read_vectors.sha256`. A test in
`crates/om-torus/tests/mind_read_vectors.rs` reads the vectors and compares the
Rust f64 `read_f64` against the pinned outputs to `1e-9` (the §8.4.2 bound for
reference paths; no bit-exact claim at this stage).

Standard library only (`decimal` and `struct`). Not `math.exp`: `exp` is a
Taylor series at 60 digits, the same pattern the toroidal check script uses.
Each case is fixed by this file (deterministic; no random numbers); rerunning
the script writes byte-identical output.

Usage: `python3 scripts/verify/mind_read_check.py`
"""
import decimal
import hashlib
import pathlib
import struct
import sys

_PREC = 60
_CTX = decimal.Context(prec=_PREC, rounding=decimal.ROUND_HALF_EVEN)
decimal.setcontext(_CTX)


def d_from_float(x):
    """f64 to Decimal via repr, exact."""
    return decimal.Decimal(repr(float(x)))


def f_from_d(x):
    """Decimal to f64 (one round)."""
    return float(x)


def d_exp(x):
    """exp at 60 digits by Taylor series. No `Context.exp`."""
    # exp(x) = exp(k) * exp(r) with r = x − k, so the series converges in |r| ≤ 1.
    x = x if isinstance(x, decimal.Decimal) else decimal.Decimal(x)
    # Range reduction: write x = k + r with k an integer and |r| ≤ 0.5.
    k = int(x.to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
    r = x - decimal.Decimal(k)
    # exp(r) by Taylor around 0.
    eps = decimal.Decimal(10) ** -(_PREC - 4)
    term = decimal.Decimal(1)
    total = decimal.Decimal(1)
    n = 1
    while True:
        term = _CTX.divide(_CTX.multiply(term, r), decimal.Decimal(n))
        total = _CTX.add(total, term)
        if term.copy_abs() < eps and n > 20 + int(r.copy_abs() * 10):
            break
        n += 1
        if n > 2000:
            raise RuntimeError("exp Taylor did not converge")
    # exp(k) = (exp(1))^k; compute exp(1) once by the same series at r = 1.
    if k == 0:
        return total
    one_r = decimal.Decimal(1)
    e1 = decimal.Decimal(1)
    tk = decimal.Decimal(1)
    n = 1
    while True:
        tk = _CTX.divide(tk, decimal.Decimal(n))
        e1 = _CTX.add(e1, tk)
        if tk < eps and n > 60:
            break
        n += 1
        if n > 2000:
            raise RuntimeError("exp(1) Taylor did not converge")
    # Repeated squaring for exp(k).
    if k > 0:
        ek = decimal.Decimal(1)
        base = e1
        kk = k
        while kk > 0:
            if kk & 1:
                ek = _CTX.multiply(ek, base)
            base = _CTX.multiply(base, base)
            kk >>= 1
        return _CTX.multiply(total, ek)
    # k < 0
    ek = decimal.Decimal(1)
    base = e1
    kk = -k
    while kk > 0:
        if kk & 1:
            ek = _CTX.multiply(ek, base)
        base = _CTX.multiply(base, base)
        kk >>= 1
    return _CTX.divide(total, ek)


def d_sqrt(x):
    """sqrt at 60 digits by Newton from f64 seed."""
    if x <= 0:
        raise ValueError("sqrt of non-positive")
    x = x if isinstance(x, decimal.Decimal) else decimal.Decimal(x)
    seed = decimal.Decimal(str(float(x) ** 0.5))
    y = seed
    for _ in range(25):
        y = _CTX.divide(_CTX.add(y, _CTX.divide(x, y)), decimal.Decimal(2))
    return y


def mind_read_decimal(h, keys, values, top_k):
    """The operator at 60-digit decimal. Inputs are lists of f64; returns list of Decimals."""
    d = len(h)
    assert d > 0
    a = len(keys)
    assert a > 0 and len(values) == a and 0 < top_k <= a
    assert all(len(k) == d for k in keys)
    assert all(len(v) == d for v in values)
    hd = [d_from_float(x) for x in h]
    scale = d_sqrt(decimal.Decimal(d))
    # Scores: h · keys[i] / sqrt(d), natural index order.
    scores = []
    for i in range(a):
        ki = [d_from_float(x) for x in keys[i]]
        s = decimal.Decimal(0)
        for j in range(d):
            s = _CTX.add(s, _CTX.multiply(hd[j], ki[j]))
        s = _CTX.divide(s, scale)
        scores.append((i, s))
    # Top-K by score (ties broken by smaller index).
    scores.sort(key=lambda p: (-p[1], p[0]))
    top = scores[:top_k]
    # Softmax over top: subtract max, exp, sum, normalise.
    sm = max(s for _, s in top)
    w = []
    for _, s in top:
        w.append(d_exp(_CTX.subtract(s, sm)))
    z = decimal.Decimal(0)
    for wi in w:
        z = _CTX.add(z, wi)
    assert z > 0
    w = [_CTX.divide(wi, z) for wi in w]
    # y = Σ w_i · values[top[i].0]
    y = [decimal.Decimal(0)] * d
    for (idx, _), wi in zip(top, w):
        vi = [d_from_float(x) for x in values[idx]]
        for j in range(d):
            y[j] = _CTX.add(y[j], _CTX.multiply(wi, vi[j]))
    return y


def to_hex_be_f64(x):
    """f64 bytes as 16-char lower-hex, big-endian."""
    return struct.pack(">d", float(x)).hex()


# Deterministic test cases. Each is (name, d, A, K, h, keys, values).
# Keys and values are exact f64 values chosen so the 60-digit reference and
# the Rust f64 code agree within 1e-9 by the §8.4.2 reference-path bound.
CASES = [
    (
        "case-01-tiny-d4-A4-K2",
        4,
        4,
        2,
        [1.0, -0.5, 0.25, 0.125],
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        [
            [10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [5.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0],
        ],
    ),
    (
        "case-02-full-softmax-d4-A4-K4",
        4,
        4,
        4,
        [1.0, -0.5, 0.25, 0.125],
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        [
            [10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [5.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0],
        ],
    ),
    (
        "case-03-single-pick-d2-A3-K1",
        2,
        3,
        1,
        [1.0, 0.25],
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        [
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
        ],
    ),
    (
        "case-04-equal-scores-tie-breaks-low-index-d2-A3-K2",
        2,
        3,
        2,
        [1.0, 0.0],
        [
            [0.5, 0.5],
            [0.5, 0.5],
            [0.0, 0.0],
        ],
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
        ],
    ),
    (
        "case-05-wider-d8-A8-K3",
        8,
        8,
        3,
        [1.0, -0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125],
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
    ),
]


def main():
    root = pathlib.Path(__file__).resolve().parent
    out = root / "mind_read_vectors.txt"
    lines = []
    header = (
        "# mind_read_vectors.txt — PR-DECOUPLE-1 stage (a) pinned reference vectors.\n"
        "# Written by scripts/verify/mind_read_check.py (packet T-6 / V2-2).\n"
        "# One line per case. Fields are separated by ' | '.\n"
        "# Fields: MR <name> | d A K | h (d hex f64s) | keys (A*d hex f64s, row-major)\n"
        "#        | values (A*d hex f64s, row-major) | y (d hex f64s)\n"
        "# Each hex f64 is 16 lower-hex chars, big-endian (struct.pack('>d', x).hex()).\n"
        "# Comparison bound: 1e-9 per §8.4.2 (reference paths).\n"
    )
    lines.append(header)
    for name, d, a, k, h, keys, values in CASES:
        y_decimal = mind_read_decimal(h, keys, values, k)
        y_hex = " ".join(to_hex_be_f64(yi) for yi in y_decimal)
        h_hex = " ".join(to_hex_be_f64(x) for x in h)
        k_hex = " ".join(to_hex_be_f64(x) for row in keys for x in row)
        v_hex = " ".join(to_hex_be_f64(x) for row in values for x in row)
        line = f"MR {name} | {d} {a} {k} | {h_hex} | {k_hex} | {v_hex} | {y_hex}\n"
        lines.append(line)
    out.write_text("".join(lines))
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    (root / "mind_read_vectors.sha256").write_text(sha + "\n")
    print(f"wrote {out} ({len(CASES)} cases)", file=sys.stderr)
    print(f"sha256 {sha}", file=sys.stderr)


if __name__ == "__main__":
    main()
