# Provenance: written in this repository (memory audit, evidence/memory-audit/PREREG.txt), 2026-12-25.
"""How small the engine's own pages and recurrent states pack with nothing lost.

    OM_STATE_DUMP=DIR OM_STATE_MATH=library OM_STATE_TEXT=held-c.u32 OM_STATE_TOKENS=256 \
        cargo test -p om-core --features mlx --release --test mlx_real_model rebuild::dump -- --ignored
    python3 -I -B scripts/bench/state_bytes.py DIR

DIR holds the dumps of two texts. Everything a code needs that is not the same for every text is fitted on held-c and
used on held-d. Sizes count every bit the reader needs: tags, group headers and bases. The group codes are decoded
again here and compared with the input, so a size printed is a size that reads back.

The layout is the engine's for Qwen3.5-0.8B at 16 tokens a page (native/rt/rt_internal.h KvLayout, rt_fx_attn.h
FxKvLayout, rt_fx_gdn.h FxGdnState).
"""
import lzma
import pathlib
import sys

import numpy as np

PAGE, SLOTS, KV_HEADS, HEAD_DIM = 16, 6, 2, 256
LAYERS, HEADS, DV, DK, CONV = 18, 16, 128, 128, 3 * 6144


def load(folder, text, math, kind):
    files = sorted(folder.glob(f"held-{text}-{math}-{kind}-*.bin"))
    if not files:
        sys.exit(f"{folder}: no held-{text}-{math}-{kind}-*.bin")
    return [f.read_bytes() for f in files]


def entropy(symbols):
    counts = np.unique(symbols, return_counts=True)[1] / symbols.size
    return float(-(counts * np.log2(counts)).sum())


def packed(raw, planes):
    """xz of the byte planes, over the whole input."""
    a = np.frombuffer(raw, np.uint8).reshape(-1, planes)
    return len(lzma.compress(a.T.tobytes(), preset=3))


def windows(exponents, width):
    """The base per channel whose window of 2**width exponents holds the most of them. exponents: [n, channels]."""
    size = 1 << width
    best = np.zeros(exponents.shape[1], np.int32)
    for c in range(exponents.shape[1]):
        counts = np.bincount(exponents[:, c], minlength=256 + size).cumsum()
        inside = counts[size - 1:] - np.concatenate([[0], counts[:-size]])
        best[c] = min(int(inside.argmax()), 256 - size)
    return best


def exponent_groups(values, bases):
    """Bits a value of bf16 [tokens, channels]: groups of 8 tokens of a channel, 3-bit, 4-bit or raw exponents behind a
    2-bit tag, sign and mantissa as they are. Decoded again and compared."""
    e = ((values >> 7) & 255).astype(np.int32)
    n, channels = e.shape
    g = e[: n // 8 * 8].reshape(-1, 8, channels)
    d3, d4 = g - bases[3], g - bases[4]
    fit3 = ((d3 >= 0) & (d3 < 8)).all(1)
    fit4 = ((d4 >= 0) & (d4 < 16)).all(1) & ~fit3
    back = np.where(fit3[:, None], (d3 & 7) + bases[3], np.where(fit4[:, None], (d4 & 15) + bases[4], g))
    assert (back == g).all()
    bits = 2 + 8 * np.where(fit3, 3, np.where(fit4, 4, 8))
    return 8 + bits.mean() / 8, float(fit3.mean()), float(fit4.mean())


def pages_bf16(folder):
    def rows(text):
        a = np.stack([np.frombuffer(p, np.uint16) for p in load(folder, text, "Library", "page")])
        # page, slot, k or v, token, head and dimension -> token, channel
        a = a.reshape(-1, SLOTS, 2, PAGE, KV_HEADS * HEAD_DIM).transpose(0, 3, 1, 2, 4)
        return a.reshape(-1, SLOTS * 2 * KV_HEADS * HEAD_DIM)

    fit, use = rows("c"), rows("d")
    bases = {w: windows(((fit >> 7) & 255).astype(np.int64), w) for w in (3, 4)}
    bits, three, four = exponent_groups(use, bases)
    whole = entropy((use >> 7) & 255)
    print(f"bf16 pages, {use.shape[0]} tokens: exponent entropy {whole:.2f} bits, mantissa {entropy(use & 127):.2f} of 7")
    print(f"  exponent groups, bases of another text: {bits:.2f} bits of 16, {16 / bits:.3f} times"
          f" (3 bits {three:.1%}, 4 bits {four:.1%}, raw {1 - three - four:.1%})")
    raw = use.T.tobytes()
    print(f"  byte planes and xz: {len(raw) / packed(raw, 2):.3f} times")


def widths(a, group):
    """Bits a value when each group of integers drops the top bits none of them uses, with a 6-bit width a group."""
    a = a.reshape(-1, group)
    top = np.maximum(a.max(1), ~a.min(1)).astype(np.uint64)
    need = np.zeros(top.shape, np.int64)
    for b in range(64):
        need += (top >> np.uint64(b)) > 0
    return 6 / group + (need + 1).mean()


def float_groups(words, group):
    """Bits a float32: a base and a width of the exponents a group, the rest as it is."""
    e = ((words >> 23) & 255).astype(np.int64).reshape(-1, group)
    span = e.max(1) - e.min(1)
    need = np.ceil(np.log2(span + 1)).astype(np.int64)
    return (8 + 4) / group + 24 + need.mean()


def ordered(words):
    """float32 bit patterns as integers in the order of the numbers."""
    w = words.astype(np.int64)
    return np.where(w >> 31, -(w & 0x7FFFFFFF), w)


def state_words(raw):
    return np.frombuffer(raw, np.uint32).reshape(LAYERS, HEADS * DV * DK + CONV)[:, : HEADS * DV * DK]


def states_f32(folder):
    states = load(folder, "d", "Library", "state")
    last, before = state_words(states[-1]), state_words(states[-1 - 64 // PAGE])
    raw = last.tobytes()
    alone = {f"exponent groups of {g}": 32 / float_groups(last, g) for g in (8, 16, 32)}
    alone["byte planes and xz"] = len(raw) / packed(raw, 4)
    print(f"float32 state after {len(states) * PAGE} tokens: exponent entropy {entropy((last >> 23) & 255):.2f} bits,"
          f" lowest byte {entropy(last & 255):.3f} of 8")
    for name, ratio in alone.items():
        print(f"  {name}: {ratio:.3f} times")
    xor = (last ^ before).tobytes()
    diff = ordered(last) - ordered(before)
    print("  against the state 64 tokens earlier:")
    print(f"    xor, byte planes and xz: {len(raw) / packed(xor, 4):.3f} times")
    print(f"    difference in groups of 8: {32 / widths(diff, 8):.3f} times")
    zig = ((diff << 1) ^ (diff >> 63)).astype(np.uint64)
    print(f"    difference, byte planes and xz: {len(raw) / packed(zig.astype('<u8').tobytes(), 8):.3f} times")


def fixed(folder):
    a = np.stack([np.frombuffer(p, np.int32) for p in load(folder, "d", "Fixed", "page")])
    a = a.reshape(-1, HEAD_DIM + 1)
    m = a[:, :HEAD_DIM].astype(np.int64)
    bits = widths(m, 8)
    size = (bits * HEAD_DIM + 32) / (32 * (HEAD_DIM + 1))
    print(f"fixed-point pages: {bits:.2f} bits of 32 a number, {size:.3f} of the page, {bits * HEAD_DIM / 16 / HEAD_DIM:.2f}"
          f" times the bf16 page; lowest byte {entropy(m & 255):.3f} of 8")
    raw = m.astype(np.int32).tobytes()
    print(f"  byte planes and xz: {packed(raw, 4) / len(raw):.3f} of the page")
    state = load(folder, "d", "Fixed", "state")[-1]
    per = len(state) // LAYERS
    n = HEADS * DV * DK
    for name, off in (("words first", 0), ("words last", per - 8 * n)):
        s = np.concatenate([np.frombuffer(state[i * per + off:i * per + off + 8 * n], np.int64) for i in range(LAYERS)])
        print(f"fixed-point state ({name}): {widths(s, 8):.2f} bits of 64 a number,"
              f" bytes from the lowest {[round(entropy((s >> b) & 255), 2) for b in range(0, 64, 8)]}")


def main():
    folder = pathlib.Path(sys.argv[1])
    pages_bf16(folder)
    states_f32(folder)
    fixed(folder)


main()
