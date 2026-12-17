"""Property E1 of PR-IEX-1 (ONE_MIND.md section 6): the CPU side, in int64.

Provenance: written in this repository (2026-12-16) from the frozen text of PR-IEX-1. It shares no code with the GPU
side: it unpacks the weights itself and adds in int64. Consumer: the verdict on E1.

Usage: python -I -B iex_e1_check.py <pack dir> <out dir of one arm>

Reads calls.txt and inputs.bin, and for every call takes the INT8 inputs from the file, the weights from the pack, and
compares the SHA-256 of the int32 sums. Beside E1, and also failing the run (certifier's review, F1 and F2):
- the s-scaled outputs, y = (beta * s) * float32(S) in numpy float32, against the digest of the GPU's y. The GPU takes
  a subnormal float32 as a zero of the same sign, in and out of each product; numpy is told to do the same (`flush`),
  so every call must match. 14 rows of layers.0 in_proj_qkv have a subnormal beta (step 2).
- the embedding's looked-up rows (`rows` lines), beta[id] * m c[id] in float32, recomputed from the pack.

A run through the model (iex_run.py sums) also has sums.bin. At the first call whose digest differs, in the order the
calls were made, both sides' sums are kept whole: first-difference-gpu.i32 and first-difference-int64.i64.

Exit 0: every digest equal. 1: a difference, named (E1, the rescaled outputs, or the looked-up rows). 2: files that are not a run of this pack.
"""
import hashlib
import json
import struct
import sys
import time

import numpy as np

WIDTH = {"X16": 16, "X8": 8}
MAGNITUDE = (0, 1, 2, 3, 4, 6, 8, 12)
TINY = np.float32(np.finfo(np.float32).tiny)


def flush(a):
    """A subnormal float32 becomes a zero of its sign, as on the GPU."""
    a = np.asarray(a, np.float32)
    return np.where(np.abs(a) < TINY, np.copysign(np.float32(0), a), a).astype(np.float32)


def stop(text):
    print("iex_e1_check: " + text)
    raise SystemExit(2)


def main():
    if len(sys.argv) != 3:
        stop("usage: iex_e1_check.py <pack dir> <out dir of one arm>")
    pack, out = sys.argv[1:]
    lines = [x.split() for x in open(out + "/calls.txt", encoding="utf-8").read().splitlines()]
    field = {x[0]: x[1:] for x in lines if x[0] != "call"}
    arm = field["arm"][0]
    if arm not in WIDTH or field["arm"][1:] != ["activations", "int8"]:
        stop("not a run of an integer arm (%s)" % " ".join(field["arm"]))
    blob = open(pack + "/%s.safetensors" % arm, "rb").read()
    if hashlib.sha256(blob).hexdigest() != field["weights_sha256"][0]:
        stop("the run is of other weights than this pack")
    data = open(out + "/inputs.bin", "rb").read()
    if hashlib.sha256(data).hexdigest() != field["inputs_sha256"][0]:
        stop("inputs.bin is not the file calls.txt names")
    size = struct.unpack("<Q", blob[:8])[0]
    head = json.loads(blob[8:8 + size])

    def part(name, dtype):
        a, b = head[name]["data_offsets"]
        return np.frombuffer(blob, dtype, count=(b - a) // np.dtype(dtype).itemsize,
                             offset=8 + size + a).reshape(head[name]["shape"])

    table = np.array([(-1 if n & 8 else 1) * MAGNITUDE[n & 7] for n in range(16)], np.int64)

    def values(name, a, b):
        """m * c of rows a..b of one matrix, int64."""
        codes, mults = part(name + ".codes", np.uint8)[a:b], part(name + ".mults", np.uint8)[a:b]
        value = np.stack([table[codes & 15], table[codes >> 4]], axis=-1).reshape(len(codes), -1)
        m = np.stack([mults & 15, mults >> 4], axis=-1).reshape(len(mults), -1).astype(np.int64)
        return value * np.repeat(m, WIDTH[arm], axis=1)
    by_tensor, order, first = {}, 0, None
    for x in lines:
        if x[0] == "call":
            f = dict(zip(x[3::2], x[4::2]))
            by_tensor.setdefault(x[1], []).append(
                (x[2], int(f["rows"]), int(f["cols"]), int(f["at"]), f["sums"], f["y"], (order, f.get("sums_at"))))
            order += 1
    packed = {n.rsplit(".", 1)[0] for n in head if n != "__metadata__"}
    if set(by_tensor) != packed:
        stop("matrices without a call: %s" % sorted(packed ^ set(by_tensor))[:3])
    began = time.time()
    wrong, calls, outputs, largest, scaled = [], 0, 0, 0, []
    for name, group in by_tensor.items():
        codes, mults = part(name + ".codes", np.uint8), part(name + ".mults", np.uint8)
        beta = part(name + ".beta", "<f4")
        rows, cols = codes.shape[0], codes.shape[1] * 2
        sums = [np.empty((g[1], rows), np.int64) for g in group]
        qs, ss = [], []
        for case, r, c, at, _, _, _ in group:
            if c != cols:
                stop("%s %s: the input has %d columns, the matrix %d" % (name, case, c, cols))
            q = np.frombuffer(data, np.int8, r * c, at).reshape(r, c)
            if q.min() < -127:
                stop("%s %s: an input of -128" % (name, case))
            qs.append(q.astype(np.int64))
            ss.append(np.frombuffer(data, "<f4", r, at + r * c).reshape(r, 1))
        for a in range(0, rows, 4096):
            value = values(name, a, a + 4096)
            for q, s in zip(qs, sums):
                s[:, a:a + 4096] = q @ value.T
        for (case, r, _, _, want, want_y, (turn, sums_at)), s, scale in zip(group, sums, ss):
            calls += 1
            outputs += s.size
            largest = max(largest, int(np.abs(s).max()))
            if hashlib.sha256(s.astype("<i4").tobytes()).hexdigest() != want:
                wrong.append("%s %s (%d rows): the GPU's sums are not the int64 sums" % (name, case, r))
                if sums_at is not None and (first is None or turn < first[0]):
                    first = (turn, name, int(sums_at), s.copy())
            y = flush(flush(flush(beta)[None, :] * flush(scale)) * s.astype(np.float32))
            if hashlib.sha256(y.astype("<f4").tobytes()).hexdigest() != want_y:
                scaled.append("%s %s" % (name, case))
    if first is not None:
        with open(out + "/sums.bin", "rb") as f:
            f.seek(first[2])
            kept = np.frombuffer(f.read(4 * first[3].size), "<i4").reshape(first[3].shape)
        kept.tofile(out + "/first-difference-gpu.i32")
        first[3].astype("<i8").tofile(out + "/first-difference-int64.i64")
        print("first differing call: number %d, %s, %d of %d sums differ; both sides kept whole" % (
            first[0], first[1], int((kept != first[3]).sum()), first[3].size))
    for x in wrong[:5]:
        print("FAIL " + x)
    print("E1 %s: %d calls over %d matrices, %d outputs, %d call(s) differ; largest |sum| %d; %.0f s" % (
        arm, calls, len(by_tensor), outputs, len(wrong), largest, time.time() - began))
    print("outputs after the rescale, against numpy float32 with the GPU's flush: %d call(s) differ" % len(scaled))
    for x in scaled[:5]:
        print("FAIL rescaled " + x)
    looked = [x for x in lines if x[0] == "rows"]
    through_model = lines[0] == ["PR-IEX-1", "E1", "run", "through", "the", "model"]
    if through_model and not looked:
        stop("a run through the model with no looked-up rows recorded")
    if looked and not through_model:
        stop("looked-up rows in a run that is not through the model")
    bad_rows = []
    for x in looked:
        f = dict(zip(x[3::2], x[4::2]))
        if x[1] not in packed:
            stop("rows of a matrix the pack does not hold: %s" % x[1])
        ids = np.array([int(i) for i in f["ids"].split(",")], np.int64)
        beta = part(x[1] + ".beta", "<f4")
        got = np.stack([values(x[1], i, i + 1)[0] for i in ids]).astype(np.float32)
        y = flush(flush(beta[ids])[:, None] * got)
        if hashlib.sha256(y.astype("<f4").tobytes()).hexdigest() != f["y"]:
            bad_rows.append("%s %s (%d ids)" % (x[1], x[2], len(ids)))
    print("looked-up rows: %d lookup(s), %d differ" % (len(looked), len(bad_rows)))
    for x in bad_rows:
        print("FAIL rows " + x)
    raise SystemExit(1 if wrong or scaled or bad_rows else 0)


main()
