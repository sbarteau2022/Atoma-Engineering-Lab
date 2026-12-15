"""Diagnosis of the PR-MLX-2 fail (8bit, case new-a, position 16). Decides nothing.

Provenance: written for this run after the verdict. It reads only the raw rows the run wrote
(ours, R32, and the two half-precision reference computations S = token by token, O = one pass)
and prints figures. It changes no gate and is not the judge. Consumer: diagnosis.txt beside it.

Usage: python -I -B diagnose.py <run root> <read> <label>     e.g. ~/dev/atoma-fixtures/mlx2-run gather-sdpa 8bit
"""
import math
import sys

import numpy as np

CASES = ("chat-b02", "chat-b04", "p1-64", "p1-256", "p1-1024", "one", "new-a", "new-b", "new-c")
ROWS, VOCAB = 33, 248320


def rows(path):
    a = np.fromfile(path, dtype="<f4")
    if a.size != ROWS * VOCAB:
        raise SystemExit(f"refused: {path} holds {a.size} values, expected {ROWS * VOCAB}")
    return a.reshape(ROWS, VOCAB).astype(np.float64)


def mad(a, b):
    return math.fsum(np.abs(a - b)) / a.size


def shift(a, b):
    """The uniform offset of a from b, and the mean absolute difference once it is removed."""
    d = a - b
    bias = math.fsum(d) / d.size
    return (bias, math.fsum(np.abs(d - bias)) / d.size)


def main(root, read, label):
    base = f"{root}/{read}/{label}"
    table = []  # (case, pos, ours, s, o, ours_s, ours_o, s_o, bias_ours, centred_ours, bias_s, centred_s, bias_o, centred_o)
    for case in CASES:
        ours = rows(f"{base}/A/{label}-{case}.OURS.f32")
        r32 = rows(f"{base}/ref/{label}-{case}.R32.f32")
        s = rows(f"{base}/ref/{label}-{case}.S.f32")
        o = rows(f"{base}/ref/{label}-{case}.O.f32")
        for p in range(ROWS):
            d = ours[p] - r32[p]
            bias = math.fsum(d) / d.size
            table.append((case, p, mad(ours[p], r32[p]), mad(s[p], r32[p]), mad(o[p], r32[p]),
                          mad(ours[p], s[p]), mad(ours[p], o[p]), mad(s[p], o[p]),
                          bias, math.fsum(np.abs(d - bias)) / d.size) + shift(s[p], r32[p]) + shift(o[p], r32[p]))
    n = len(table)
    print(f"read {read} label {label} positions {n}")
    print("\n1. The failing position and its neighbours (mean absolute differences over all logits)")
    print("   pos   ours-R32   S-R32     O-R32     bound     ours-S    ours-O    S-O       bias(ours-R32)  ours-R32 after removing bias")
    for t in table:
        if t[0] == "new-a" and 12 <= t[1] <= 20:
            print(f"   {t[1]:>3}   {t[2]:.5f}   {t[3]:.5f}   {t[4]:.5f}   {2 * max(t[3], t[4]):.5f}   "
                  f"{t[5]:.5f}   {t[6]:.5f}   {t[7]:.5f}   {t[8]:+.5f}        {t[9]:.5f}")

    ours = np.array([t[2] for t in table]); s = np.array([t[3] for t in table]); o = np.array([t[4] for t in table])
    print("\n2. Is ours as close to R32 as the reference's own half-precision arms? (all positions)")
    for name, v in (("ours", ours), ("S (mlx-lm token by token)", s), ("O (mlx-lm one pass)", o)):
        print(f"   {name:<28} mean {v.mean():.5f}  median {np.median(v):.5f}  max {v.max():.5f}")
    print(f"   positions where ours is the closest of the three to R32: {int(((ours <= s) & (ours <= o)).sum())} of {n}")
    print(f"   positions where ours is the farthest of the three:       {int(((ours >= s) & (ours >= o)).sum())} of {n}")
    print(f"   mean of ours-S {np.mean([t[5] for t in table]):.5f}, ours-O {np.mean([t[6] for t in table]):.5f}, S-O {np.mean([t[7] for t in table]):.5f}")

    print("\n3. Gate 1 applied to the reference's own arms, each judged by the other alone (leave one out)")
    print("   This asks how often a half-precision computation that is correct by construction would fail")
    print("   a bound of twice the other arm's error. It is not the block's gate, whose bound takes both.")
    fs = [(t[0], t[1]) for t in table if t[3] > 2 * t[4]]
    fo = [(t[0], t[1]) for t in table if t[4] > 2 * t[3]]
    print(f"   S against 2 x (O-R32): {len(fs)} of {n} fail {fs[:12]}")
    print(f"   O against 2 x (S-R32): {len(fo)} of {n} fail {fo[:12]}")
    fa = [(t[0], t[1]) for t in table if t[2] > 2 * t[3]]
    fb = [(t[0], t[1]) for t in table if t[2] > 2 * t[4]]
    print(f"   ours against 2 x (S-R32): {len(fa)} of {n} fail; ours against 2 x (O-R32): {len(fb)} of {n} fail")
    print(f"   ours against the block's bound 2 x max(S-R32, O-R32): "
          f"{sum(1 for t in table if t[2] > 2 * max(t[3], t[4]))} of {n} fail")

    print("\n4. How unusual is the reference's own error at the failing position?")
    e = np.maximum(s, o)
    f = next(t for t in table if t[0] == "new-a" and t[1] == 16)
    ef = max(f[3], f[4])
    print(f"   e_mean there {ef:.5f}; rank {int((e < ef).sum()) + 1} smallest of {n}; median e_mean {np.median(e):.5f}")
    print(f"   ours there {f[2]:.5f}; share of positions where ours is at least that large: {float((ours >= f[2]).mean()):.3f}")
    print(f"   correlation of ours with e_mean across positions: {float(np.corrcoef(ours, e)[0, 1]):.3f}")

    print("\n5. The uniform offset. Adding one constant to every logit changes no probability and no order.")
    bo = np.abs([t[8] for t in table]); bs = np.abs([t[10] for t in table]); bb = np.abs([t[12] for t in table])
    co = np.array([t[9] for t in table]); cs = np.array([t[11] for t in table]); cb = np.array([t[13] for t in table])
    for name, b, c in (("ours", bo, co), ("S", bs, cs), ("O", bb, cb)):
        print(f"   {name:<5} |offset| mean {b.mean():.5f} max {b.max():.5f};  error with the offset removed: mean {c.mean():.5f} max {c.max():.5f}")
    print(f"   at new-a 16: offsets ours {f[8]:+.5f}, S {f[10]:+.5f}, O {f[12]:+.5f}; with the offset removed ours {f[9]:.5f}, S {f[11]:.5f}, O {f[13]:.5f}")
    print(f"   ours with offsets removed against 2 x max(S, O) with offsets removed: "
          f"{sum(1 for t in table if t[9] > 2 * max(t[11], t[13]))} of {n} fail (not the block's gate)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
