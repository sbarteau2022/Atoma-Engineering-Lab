"""Calibration of PR-MLX-3 (ONE_MIND.md section 6): mlx-lm's two half-precision computations against its
float32 pass, on the thirteen cases. No run of ours is read or made.

Provenance: written for this repository, 2026-12-16; the computations are reference.py's, loaded from it.
Consumer: evidence/m1/mlx3/calibration/run.sh.

Usage: python -I -B calibrate_mlx3.py <checkpoint dir> <case file> <out rows.tsv> <label>
The 32 fed ids of a case are the ones mlx-lm's token-by-token computation chooses greedily. One line per
position and arm is appended: the offset, the shape error, the plain mean error, d, whether the position is
decided, and the sha256 of the whole case's rows, so a later run can tell whether it saw the same logits.
"""
import hashlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ckpt, cases_path, out_path, label = sys.argv[1:5]
ref = module("reference", os.path.join(HERE, "reference.py"))
g3 = module("pr_mlx3", os.path.join(HERE, "..", "..", "..", "scripts", "verify", "pr_mlx3.py"))
mx = ref.mx

digest = ref.load_weights_digest().weights_digest(ckpt)
if digest != g3.g2.WEIGHTS_DIGEST[label]:
    raise SystemExit("refused: %s is not the %s checkpoint (weights_digest=%s)" % (ckpt, label, digest))
cases = g3.read_cases(cases_path)
model, _ = ref.load(ckpt)
model32, _ = ref.load(ckpt)
model32.update(
    ref.tree_map(lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p, model32.parameters())
)
mx.eval(model32.parameters())
new = not os.path.exists(out_path)
with open(out_path, "a") as out:
    if new:
        out.write("label\tcase\tpos\tarm\toffset\tshape\tmean\td\tdecided\trows_sha256\tR32_sha256\tfed\n")
    for name in g3.CASES:
        ids = cases[name]
        s, fed = ref.stepwise(model, ids)
        o = ref.one_pass(model, ids, fed)
        out32 = model32(mx.array([ids + fed]))
        if str(out32.dtype) != g3.g2.R32_DTYPE:
            raise SystemExit("refused: the float32 pass returned %s" % out32.dtype)
        r = out32[0, len(ids) - 1 :, :]
        mx.eval(r)
        vocab = s.shape[1]
        raw_r, nr = ref.as_rows(r, vocab)
        arms = {"S": ref.as_rows(s, vocab), "O": ref.as_rows(o, vocab)}
        sha = {a: hashlib.sha256(raw).hexdigest() for a, (raw, _) in arms.items()}
        for j in range(g3.g2.ROWS):
            q = g3.g2.ref_position(nr[j], arms["S"][1][j], arms["O"][1][j])
            for a in g3.ARMS:
                x = arms[a][1][j]
                offset, shape = g3.offset_and_shape(x, nr[j])
                out.write("%s\t%s\t%d\t%s\t%.17g\t%.17g\t%.17g\t%.17g\t%s\t%s\t%s\t%s\n" % (
                    label, name, j, a, offset, shape, g3.g2.mean_abs(x, nr[j]), q["d"],
                    "yes" if q["decided"] else "no", sha[a], hashlib.sha256(raw_r).hexdigest(),
                    fed[j] if j < g3.g2.FED else "-"))
        out.flush()
        print(label, name, "done", flush=True)
        del s, o, r, out32, nr, raw_r, arms
        mx.clear_cache()
