#!/usr/bin/env python3
# Provenance: written in this repository for packet P7-05 (ONE_MIND.md 3.7.1); first
# commit 77223a3. No source repository.
"""The decimal layer, checked against a second arbitrary-precision method.

Not `math.sin`, `math.cos`, `math.exp`, `math.log` or `math.asin`, and not
the Taylor / `Context.exp` / Newton functions in `toroidal_math_check.py`.
Sin and cos are a Machin pi, argument reduction, then a Taylor series.
Exp is its own Taylor series. Ln is Newton on that exp. Asin is its power
series. An integer power is repeated squaring. Each result is rounded to
the nearest double and compared with the value written in
`scripts/verify/d2_vectors.txt`.

    python3 -B -m unittest scripts/verify/test_decimal_rounding.py
"""
import struct
import unittest
from decimal import Decimal, ROUND_HALF_EVEN, Context, localcontext
from pathlib import Path

_PREC = 80
_CTX = Context(prec=_PREC, rounding=ROUND_HALF_EVEN)
_VECTORS = Path(__file__).with_name("d2_vectors.txt")


def _atan_series(z):
    """atan for |z| <= 1. The series is not the sine series."""
    z2 = z * z
    term = z
    total = z
    n = 1
    while True:
        term *= -z2
        n += 2
        nxt = total + term / Decimal(n)
        if nxt == total:
            return total
        total = nxt


def _pi():
    with localcontext(_CTX):
        return 16 * _atan_series(Decimal(1) / 5) - 4 * _atan_series(Decimal(1) / 239)


_PI = _pi()


def _sin_cos(x):
    """sin, cos of an exact double after reduction by the Machin pi."""
    with localcontext(_CTX):
        xd = Decimal(x)
        turn = 2 * _PI
        q = int((xd / turn).to_integral_value(rounding=ROUND_HALF_EVEN))
        reduced = xd - Decimal(q) * turn
        if reduced > _PI:
            reduced -= turn
        elif reduced < -_PI:
            reduced += turn
        term = Decimal(1)
        cos = Decimal(1)
        sin = Decimal(0)
        k = 0
        while True:
            k += 1
            term *= reduced / Decimal(k)
            if k % 4 == 1:
                sin += term
            elif k % 4 == 2:
                cos -= term
            elif k % 4 == 3:
                sin -= term
            else:
                cos += term
            if abs(term) < Decimal(10) ** -(_PREC - 8) and k > abs(reduced) + 2:
                return sin, cos


def _exp(xd):
    with localcontext(_CTX):
        if not isinstance(xd, Decimal):
            xd = Decimal(xd)
        n = int(xd.to_integral_value(rounding=ROUND_HALF_EVEN))
        frac = xd - n
        term = Decimal(1)
        total = Decimal(1)
        k = 0
        while True:
            k += 1
            term *= frac / Decimal(k)
            total += term
            if abs(term) < Decimal(10) ** -(_PREC - 8):
                break
        e = Decimal(1)
        term = Decimal(1)
        k = 0
        while True:
            k += 1
            term /= Decimal(k)
            e += term
            if term < Decimal(10) ** -(_PREC - 8):
                break
        return total * (e ** n) if n >= 0 else total / (e ** (-n))


def _ln(x):
    """ln by scaling into [0.5, 2] with atanh(1/3) = ln(2)/2, then Newton on exp."""
    with localcontext(_CTX):
        target = Decimal(x) if not isinstance(x, Decimal) else x
        z = Decimal(1) / 3
        z2 = z * z
        term = z
        total = z
        n = 1
        while True:
            term *= z2
            n += 2
            nxt = total + term / Decimal(n)
            if nxt == total:
                ln2 = 2 * total
                break
            total = nxt
        y = Decimal(0)
        t = target
        while t > 2:
            t /= 2
            y += ln2
        while t < Decimal("0.5"):
            t *= 2
            y -= ln2
        y += t - 1
        for _ in range(8):
            ey = _exp(y)
            y -= (ey - target) / ey
        return y


def _asin(x):
    """Power series. Not Newton on sin."""
    with localcontext(_CTX):
        z = Decimal(x)
        if z == 0:
            return Decimal(0)
        z2 = z * z
        term = z
        total = z
        n = 1
        while True:
            term *= z2 * Decimal((2 * n - 1) ** 2) / Decimal((2 * n) * (2 * n + 1))
            total += term
            n += 1
            if abs(term) < Decimal(10) ** -(_PREC - 8):
                return total


def _ipow(x, n):
    with localcontext(_CTX):
        base = Decimal(x)
        result = Decimal(1)
        exp = n
        while exp:
            if exp & 1:
                result *= base
            base *= base
            exp >>= 1
        return result


def _nearest(approx):
    """Nearest double, refused when the approximation is not closer to it than to a neighbor."""
    cand = float(approx)
    up = math_next(cand, True)
    down = math_next(cand, False)
    gap = min(abs(Decimal(up) - approx), abs(approx - Decimal(down)))
    dist = abs(approx - Decimal(cand))
    if dist >= gap:
        raise AssertionError(f"ambiguous rounding of {approx} near {cand.hex()}")
    return cand


def math_next(value, up):
    """nextUp / nextDown without `math.nextafter` (kept out so the file does not import math)."""
    if value != value:  # NaN
        return value
    bits = struct.unpack(">Q", struct.pack(">d", value))[0]
    if value == 0.0 and not up:
        return struct.unpack(">d", struct.pack(">Q", 0x8000000000000001))[0]
    if value == 0.0 and up:
        return struct.unpack(">d", struct.pack(">Q", 1))[0]
    sign = bits >> 63
    mag = bits & ((1 << 63) - 1)
    step = 1 if (up and sign == 0) or (not up and sign == 1) else -1
    mag += step
    return struct.unpack(">d", struct.pack(">Q", (sign << 63) | mag))[0]


def _hx(value):
    return struct.pack(">d", float(value)).hex()


def _f64(hex_bits):
    return struct.unpack(">d", bytes.fromhex(hex_bits))[0]


class DecimalLayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = _VECTORS.read_text(encoding="utf-8").splitlines()

    def test_k1_kernels_are_the_once_rounded_power(self):
        rows = [line.split() for line in self.lines if line.startswith("K1 ")]
        self.assertEqual(len(rows), 256)
        for n_hex, delta_hex, kernel_hex in (row[1:] for row in rows):
            n = int(n_hex, 16)
            delta = _f64(delta_hex)
            _sin, cos = _sin_cos(delta)
            with localcontext(_CTX):
                power = (Decimal(1) + cos) ** n
            self.assertEqual(kernel_hex, _hx(_nearest(power)), f"K1 n={n} delta={delta_hex}")

    def test_clk_offset_is_the_once_rounded_asin(self):
        rows = [line.split() for line in self.lines if line.startswith("CLK ")]
        self.assertEqual(len(rows), 2)
        for row in rows:
            detune = _f64(row[3])
            coupling = _f64(row[2])
            written = row[6]
            if detune == 0.0:
                self.assertEqual(written, _hx(0.0))
            else:
                self.assertEqual(written, _hx(_nearest(_asin(detune / coupling))))

    def test_hld_powers_are_once_rounded(self):
        rows = [line.split() for line in self.lines if line.startswith("HLD ")]
        self.assertEqual(len(rows), 2)
        for row in rows:
            rho = _f64(row[1])
            amplitude = _f64(row[3])
            steps = int(row[4], 16)
            written = row[6]
            power = _nearest(_ipow(1.0 - rho, steps))
            self.assertEqual(written, _hx(amplitude * power), row)

    def test_lxn_matches_independent_exp_and_ln(self):
        import math

        row = next(line.split() for line in self.lines if line.startswith("LXN "))
        rho, drive, threshold, octave, gain, amplitude = (_f64(row[i]) for i in range(1, 7))
        turns = int(row[7], 16)
        u = _nearest(_ln(amplitude))
        crossings = 0
        for _ in range(turns):
            prev = _nearest(_exp(Decimal(u)))
            nxt = (1.0 - rho) * gain * prev + drive
            u = _nearest(_ln(nxt))
            extra = 0
            if nxt >= threshold:
                whole = math.floor((u - _nearest(_ln(threshold))) / octave)
                extra = int(whole) if whole > 0 else 0
                u -= extra * octave
                cur = _nearest(_exp(Decimal(u)))
                guard = 0
                while cur >= threshold and guard < 4:
                    u -= octave
                    extra += 1
                    cur = _nearest(_exp(Decimal(u)))
                    guard += 1
            crossings += extra
        final = _nearest(_exp(Decimal(u)))
        self.assertEqual(row[8], _hx(final))
        self.assertEqual(int(row[9], 16), crossings)

    def test_hrc_amplitude_uses_the_once_rounded_exp(self):
        """`leaked * exp(s)` then another leak. `leaked` is integer arithmetic."""
        row = next(line.split() for line in self.lines if line.startswith("HRC "))
        rho = _f64(row[1])
        theta = _f64(row[2])
        amplitude = _f64(row[3])
        recall_at = int(row[4], 16)
        surprise = _f64(row[5])
        query_at = int(row[6], 16)
        written = row[7]
        after = _leaked(amplitude, recall_at, rho, theta) * _nearest(_exp(surprise))
        later = _leaked(after, query_at - recall_at, rho, theta)
        self.assertEqual(written, _hx(later))

    def test_krun_readouts_and_bounds_match_independent_sin_cos(self):
        rows = [line.split() for line in self.lines if line.startswith("KRUN ")]
        self.assertEqual(len(rows), 3)
        state = None
        for idx, row in enumerate(rows):
            n = int(row[1], 16)
            eps = _f64(row[2])
            leak = _f64(row[3])
            phase = _f64(row[4])
            weight = _f64(row[5])
            value = _f64(row[6])
            query = _f64(row[7])
            if state is None or state[0] != (n, eps, leak):
                width = 2 * n + 1
                state = [(n, eps, leak), [0.0] * width, [0.0] * width, 0.0, 0.0]
            _, z, s, wsum, wv = state
            keep = 1.0 - leak
            z[:] = [x * keep for x in z]
            s[:] = [x * keep for x in s]
            wsum *= keep
            wv *= keep
            f = _phi_of(n, phase)
            for j in range(len(z)):
                z[j] += weight * f[j]
                s[j] += weight * f[j] * value
            wsum += weight
            wv += weight * value
            state[3] = wsum
            state[4] = wv
            q = _phi_of(n, query)
            norm = eps * wsum + sum(q[j] * z[j] for j in range(len(z)))
            numer = eps * wv + sum(q[j] * s[j] for j in range(len(z)))
            readout = numer / norm
            bound = max(
                1e-9,
                1.6e-8 * wsum * (2 ** n) * (abs(value) + abs(readout)) / abs(norm),
            )
            self.assertEqual(row[8], _hx(readout), f"KRUN[{idx}] readout")
            self.assertEqual(row[9], _hx(bound), f"KRUN[{idx}] bound")


def _binom(n, k):
    k = min(k, n - k)
    c = 1
    for i in range(k):
        c = c * (n - i) // (i + 1)
    return c


def _phi_of(n, theta):
    with localcontext(_CTX):
        scale0 = Decimal(_binom(2 * n, n)) / Decimal(1 << n)
        f = [_nearest(scale0.sqrt())]
        for m in range(1, n + 1):
            cm = Decimal(2 * _binom(2 * n, n - m)) / Decimal(1 << n)
            scale = _nearest(cm.sqrt())
            sin_v, cos_v = _sin_cos(m * theta)
            f.append(scale * _nearest(cos_v))
            f.append(scale * _nearest(sin_v))
        return f


def _q_from(value):
    """Round half away from zero, the same rule as `om_fixed::from_f64`."""
    scaled = float(value) * 2147483648.0
    if scaled < 0.0:
        raise AssertionError("negative amplitude")
    return int(scaled + 0.5)


def _leaked(amplitude, steps, rho, theta):
    if rho == 0.0 or steps == 0:
        return amplitude
    keep = _q_from(1.0 - rho)
    raw = _q_from(amplitude)
    for _ in range(steps):
        if raw / 2147483648.0 < theta:
            break
        raw = (raw * keep) >> 31
    return raw / 2147483648.0


if __name__ == "__main__":
    unittest.main()
