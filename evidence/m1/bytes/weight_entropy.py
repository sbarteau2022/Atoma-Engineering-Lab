"""Order-0 entropy of a checkpoint's stored quantized weight codes (first reading for packet K-10).

Provenance: written in this repository on the M1 for the owner's question of 2026-12-15 about
lossless bytes. Measurement only; it is outside the model boundary and no engine code calls it.
Consumer: the files beside it and ONE_MIND 8.4.7 (K-10).

What is counted: the uint32 tensors of the language model, which hold the packed quantized codes.
Each is split into its codes (bytes for 8 bits, nibbles for 4 bits) and histogrammed. NOT counted
in the entropy: scales, biases and every other floating-point tensor (their bytes are reported as
one total), and every tensor under vision_tower. (the text executor ignores that prefix).

The figure is the plain per-symbol (order-0) entropy: the size a coder reaches when it models each
code alone. A coder conditioned on neighbouring codes or on the group may go lower; that is not
measured here.

Usage: python -I -B weight_entropy.py <checkpoint dir> <bits: 8 or 4> <weights_digest.py> <per-tensor tsv out>
"""
import importlib.util
import math
import os
import sys

import mlx.core as mx
import mlx_lm
import numpy as np

IGNORED_PREFIX = "vision_tower."


def entropy(hist):
    n = int(hist.sum())
    return -math.fsum(int(c) / n * math.log2(int(c) / n) for c in hist if c)


def main(ckpt, bits, digest_py, tsv):
    bits = int(bits)
    if bits not in (8, 4):
        raise SystemExit("refused: bits is 8 or 4")
    spec = importlib.util.spec_from_file_location("weights_digest", digest_py)
    wd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wd)
    total = np.zeros(1 << bits, dtype=np.int64)
    per, other_bytes, other_n, skipped = [], 0, 0, 0
    for f in sorted(os.listdir(ckpt)):
        if not f.endswith(".safetensors"):
            continue
        for name, v in sorted(mx.load(os.path.join(ckpt, f)).items()):
            if name.startswith(IGNORED_PREFIX):
                skipped += 1
                continue
            if v.dtype != mx.uint32:
                other_bytes += v.nbytes
                other_n += 1
                continue
            b = np.array(v).view(np.uint8).ravel()
            if bits == 4:
                b = np.concatenate([b & 15, b >> 4])
            h = np.bincount(b, minlength=1 << bits).astype(np.int64)
            total += h
            per.append((name, tuple(v.shape), h))
    n = int(total.sum())
    if n == 0:
        raise SystemExit("refused: no uint32 tensors found, so there is nothing to measure")
    with open(tsv, "w") as out:
        out.write("tensor\tshape\tcodes\tentropy_bits\t" + "\t".join("n%d" % i for i in range(1 << bits)) + "\n")
        for name, shape, h in per:
            out.write("%s\t%s\t%d\t%.6f\t%s\n" % (name, "x".join(map(str, shape)), int(h.sum()), entropy(h),
                                                  "\t".join(str(int(c)) for c in h)))
    h_all = entropy(total)
    h_per = math.fsum(entropy(h) * int(h.sum()) for _, _, h in per) / n
    print("checkpoint %s" % os.path.basename(ckpt.rstrip("/")))
    print("weights_digest %s" % wd.weights_digest(ckpt))
    print("mlx %s mlx_lm %s numpy %s" % (mx.__version__, mlx_lm.__version__, np.__version__))
    print("bits %d" % bits)
    print("counted_tensors %d (uint32, the packed codes)" % len(per))
    print("not_counted_float_tensors %d bytes %d (scales, biases, norms and the like)" % (other_n, other_bytes))
    print("skipped_tensors_under_%s %d" % (IGNORED_PREFIX, skipped))
    print("codes %d stored_bytes %d" % (n, n * bits // 8))
    print("entropy_one_table_all_tensors %.6f bits_per_code bytes %.0f share_of_stored %.4f" % (h_all, n * h_all / 8, h_all / bits))
    print("entropy_one_table_per_tensor %.6f bits_per_code bytes %.0f share_of_stored %.4f" % (h_per, n * h_per / 8, h_per / bits))
    es = sorted((entropy(h), name) for name, _, h in per)
    print("lowest_tensor %.4f %s" % es[0])
    print("highest_tensor %.4f %s" % es[-1])


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
