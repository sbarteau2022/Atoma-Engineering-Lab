"""The integer linear layer of PR-IEX-1 at its limits, which the model's own numbers never reach.

Provenance: written in this repository (2026-12-16) for PR-IEX-1. Consumer: tests/iex_e1_faults.sh.
Usage: python -I -B test_iex_linear.py [dir of iex_linear.py]
The inputs here are constructed: they test the arithmetic, and no result of PR-IEX-1 is read from them.
"""
import os
import sys

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx
import numpy as np

from iex_linear import ExactLinear, quantize

bad = []


def check(name, ok):
    print(("ok " if ok else "FAIL ") + name)
    if not ok:
        bad.append(name)


def layer(level, mult, cols, rows=2):
    """Every weight the same level index and multiplier, but for row 1's first block: one 1 and fifteen 0."""
    codes = np.full((rows, cols // 2), level | level << 4, np.uint8)
    mults = np.full((rows, cols // 32), mult | mult << 4, np.uint8)
    codes[1, :8] = 0
    codes[1, 0] = 1
    mults[1, 0] = mult << 4 | 1
    return ExactLinear(codes, mults, np.ones(rows, np.float32), 16)


# The largest sum there is, 3584 * 127 * 120 = 54,620,160, and one that needs every bit: row 1 is odd.
for sign, level in ((1, 7), (-1, 15)):
    big = layer(level, 10, 3584)
    q = np.full((3, 3584), 127, np.float32)
    q[2, ::2] = -127
    want = q.astype(np.int64) @ np.array(big.mc).astype(np.int64).T
    got = np.array(big.sums(mx.array(q)))
    check("the largest sum, sign %+d (%d)" % (sign, want[0, 0]), abs(want[0, 0]) == 54620160 and (got == want).all())
    check("an odd sum above 2^24, sign %+d (%d)" % (sign, want[0, 1]),
          abs(want[0, 1]) > 2 ** 24 and want[0, 1] % 2 == 1 and got[0, 1] == want[0, 1])
    one = np.concatenate([np.array(big.sums(mx.array(q[i:i + 1]))) for i in range(3)])
    check("one row at a time, sign %+d" % sign, (one == want).all())

x = np.array([[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, 126.5, -127.0], [0.0] * 8], np.float32)
q, s = (np.array(v) for v in quantize(mx.array(x)))
check("halves go to even", q[0].tolist() == [127, 0, 2, 2, 0, -2, 126, -127] and s[0, 0] == 1)
check("a row of zeros gives s = 0 and q = 0", not q[1].any() and s[1, 0] == 0)
try:
    layer(7, 10, 64)(mx.zeros((1, 64), mx.bfloat16))
    check("an input that is not float32 is refused", False)
except TypeError:
    check("an input that is not float32 is refused", True)
print("test_iex_linear: " + ("FAILED" if bad else "ok"))
raise SystemExit(1 if bad else 0)
