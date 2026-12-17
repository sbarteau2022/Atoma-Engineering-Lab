"""The integer linear layer of PR-IEX-1 (ONE_MIND.md section 6) on MLX.

Provenance: written in this repository (2026-12-16) from the frozen text of PR-IEX-1; the weight format is
arXiv:2611.00486 v2's. Consumers: iex_e1_dev.py, and iex_run.py when it is built.

    s   = max|x| / 127                          float32, per row of x
    q   = round_half_even(x / s), in +-127      a row of zeros gives s = 0, q = 0
    S_n = sum over k of q_k (m c)_{n,k}         exact: float32 over at most 1,024 of K, joined in int32
    y_n = (beta_n * s) * float32(S_n)           three fixed roundings

A product is at most 127 * 120 = 15,240, so 1,024 of them stay below 2^24 and every partial sum is an integer that
float32 holds, in any order and with or without fused multiply-add.
"""
import mlx.core as mx
import numpy as np

CHUNK = 1024
# Outputs widened to float32 at a time, so the head (248,320 rows) does not take 1 GB at once.
ROWS = 32768
LEVELS = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.int8)


def unpack(codes, mults, width):
    """m * c as int8, [N, K], from the packed parts (layout: iex_pack/src/main.rs)."""
    n, half = codes.shape
    c = np.empty((n, half * 2), np.int8)
    c[:, 0::2] = LEVELS[codes & 15]
    c[:, 1::2] = LEVELS[codes >> 4]
    m = np.empty((n, mults.shape[1] * 2), np.int8)
    m[:, 0::2] = mults & 15
    m[:, 1::2] = mults >> 4
    if m.shape[1] * width != c.shape[1]:
        raise ValueError("the multipliers do not fit the codes (blocks=%d, width=%d, columns=%d)"
                         % (m.shape[1], width, c.shape[1]))
    return c * np.repeat(m, width, axis=1)


def quantize(x):
    """(q, s) of float32 rows: q float32 integers in +-127, s [.., 1]."""
    s = mx.max(mx.abs(x), axis=-1, keepdims=True) / mx.array(127, mx.float32)
    q = mx.clip(mx.round(x / mx.where(s == 0, mx.array(1, mx.float32), s)), -127, 127)
    return q, s


class ExactLinear:
    """One packed matrix. `record`, if given, is called with (q int8, s, S int32, y) of every call."""

    def __init__(self, codes, mults, beta, width, record=None):
        self.mc = mx.array(unpack(codes, mults, width))
        self.beta = mx.array(beta)
        self.record = record

    def weight(self):
        """beta * m * c in float32: the embedding's rows, and the arm X16w."""
        return self.beta[:, None] * self.mc.astype(mx.float32)

    def sums(self, q):
        out = []
        for a in range(0, self.mc.shape[0], ROWS):
            total = None
            for k in range(0, self.mc.shape[1], CHUNK):
                w = self.mc[a:a + ROWS, k:k + CHUNK].astype(mx.float32)
                part = mx.matmul(q[..., k:k + CHUNK], w.T).astype(mx.int32)
                total = part if total is None else total + part
            mx.eval(total)
            out.append(total)
        return mx.concatenate(out, axis=-1)

    def __call__(self, x):
        if x.dtype != mx.float32:
            raise TypeError("the integer linear layer takes float32 (got=%s)" % x.dtype)
        q, s = quantize(x)
        total = self.sums(q)
        y = (self.beta * s) * total.astype(mx.float32)
        if self.record is not None:
            self.record(q.astype(mx.int8), s, total, y)
        return y
