"""The arm X16w of PR-IEX-1 (ONE_MIND.md section 6): its float32 weights, recomputed from the pack.

Provenance: written in this repository (2026-12-17) for finding F1 of the certifier's review of step 4
(`evidence/review/iex-1-step4-R15.txt`). It shares no code with the GPU side: it unpacks the X16 pack itself. Consumer:
the test of step 4 (`scripts/quant/tests/iex_step4_dev.sh`) and the review.

Usage: python -I -B iex_x16w_check.py <pack dir> <X16w-arm.txt>

X16w's weight is beta * m * c in float32, one product of exact inputs, so numpy gives the GPU's bits once it, like the
GPU, takes a subnormal float32 as a zero of the same sign (14 rows of layers.0 in_proj_qkv have a subnormal beta). For
every matrix of the pack the record must hold one `weight <name> sha256 <hex>` line, and the digests must be equal.

Exit 0: every weight equal. 1: a difference, named. 2: files that are not a record of this pack.
"""
import hashlib
import json
import struct
import sys

import numpy as np

MAGNITUDE = (0, 1, 2, 3, 4, 6, 8, 12)
TINY = np.float32(np.finfo(np.float32).tiny)
BLOCK = 8192


def stop(text):
    print("iex_x16w_check: " + text)
    raise SystemExit(2)


def flush(a):
    """A subnormal float32 becomes a zero of its sign, as on the GPU."""
    return np.where(np.abs(a) < TINY, np.copysign(np.float32(0), a), a).astype(np.float32)


def main():
    if len(sys.argv) != 3:
        stop("usage: iex_x16w_check.py <pack dir> <X16w-arm.txt>")
    pack, record = sys.argv[1:]
    lines = [x.split() for x in open(record, encoding="utf-8").read().splitlines()]
    if ["arm", "X16w"] != [x for x in lines if x and x[0] == "arm"][0][:2]:
        stop("not a record of the arm X16w")
    blob = open(pack + "/X16.safetensors", "rb").read()
    named = [x[1] for x in lines if x and x[0] == "pack_sha256"]
    if named != [hashlib.sha256(blob).hexdigest()]:
        stop("the record is of other weights than this pack")
    want = {}
    for x in lines:
        if x and x[0] == "weight":
            if len(x) != 4 or x[2] != "sha256" or x[1] in want:
                stop("a weight line that is not one name and one digest: %s" % " ".join(x))
            want[x[1]] = x[3]
    size = struct.unpack("<Q", blob[:8])[0]
    head = json.loads(blob[8:8 + size])

    def part(name, dtype):
        a, b = head[name]["data_offsets"]
        return np.frombuffer(blob, dtype, count=(b - a) // np.dtype(dtype).itemsize,
                             offset=8 + size + a).reshape(head[name]["shape"])

    packed = sorted({n.rsplit(".", 1)[0] for n in head if n != "__metadata__"})
    if set(want) != set(packed):
        stop("matrices of the pack without a weight line, or lines without a matrix: %s"
             % sorted(set(want) ^ set(packed))[:3])
    table = np.array([(-1 if n & 8 else 1) * MAGNITUDE[n & 7] for n in range(16)], np.float32)
    wrong = []
    for name in packed:
        codes, mults = part(name + ".codes", np.uint8), part(name + ".mults", np.uint8)
        beta = flush(part(name + ".beta", "<f4"))
        width = codes.shape[1] * 2 // (mults.shape[1] * 2)
        if width != 16 or mults.shape[1] * 2 * width != codes.shape[1] * 2:
            stop("%s: the multipliers do not fit the codes at width 16" % name)
        h = hashlib.sha256()
        for a in range(0, codes.shape[0], BLOCK):
            c, m = codes[a:a + BLOCK], mults[a:a + BLOCK]
            value = np.stack([table[c & 15], table[c >> 4]], axis=-1).reshape(len(c), -1)
            mult = np.stack([m & 15, m >> 4], axis=-1).reshape(len(m), -1).astype(np.float32)
            value = value * np.repeat(mult, width, axis=1)      # m c: an integer of at most 120, exact in float32
            h.update(flush(beta[a:a + BLOCK, None] * value).astype("<f4").tobytes())
        if h.hexdigest() != want[name]:
            wrong.append(name)
    for name in wrong[:5]:
        print("FAIL weight %s: the arm's float32 weight is not beta m c" % name)
    print("X16w: %d matrices, %d differ" % (len(packed), len(wrong)))
    raise SystemExit(1 if wrong else 0)


if __name__ == "__main__":
    main()
