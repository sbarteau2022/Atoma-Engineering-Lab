"""PR-MLX-3 (ONE_MIND.md section 6): the uniform logit offset, the bounds that use it, the case file.

Provenance: written for this repository from the draft block PR-MLX-3, 2026-12-16. Consumers:
sandbox/mlx-executor/parity/calibrate_mlx3.py, and the judge of PR-MLX-3, which is to load the same
functions. Everything PR-MLX-3 does not change is taken from pr_mlx2.py, which is not edited.

Python is the reference and the check only. Nothing here is inside the model boundary.

Usage (python -I -B):
  pr_mlx3.py cases <PR-MLX-2 case file> <held-out directory> <out case file>
  pr_mlx3.py bounds <rows.tsv> <out summary>      the offset bounds, from the arms' rows alone

The offset of a row x at a position is the mean of x - R32 over the vocabulary. The shape error is the
mean of |x - offset - R32|. Means are exactly rounded sums over float64, as in pr_mlx2.py.
"""
import importlib.util
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pr_mlx2", os.path.join(HERE, "pr_mlx2.py"))
g2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g2)

# Name, ids, sha256 of the text, sha256 of the little-endian u32 ids.
HELD = {
    "held-a": (34, "b883e85917e2df42761ea220c6b461c82b27de70294cc8bc9275f163d2de82b9", "eee944501ab56e2ac272b7d8f0b1cc69cb1ce8d7fb953b2c29f8bf7c8656c3f9"),
    "held-b": (256, "729d074cdd8e7d8894e2a8958f9238040a09d563c229840e0830256f7b48f833", "2b118709bc8fb85e76d406fcf3ff4570a9aa8cb934b65c0ba4a4a4bacbeda760"),
    "held-c": (512, "dbea2bd3d77b04c1361b30b143f926288ed2b9fa7891375698b37f84028213e7", "8c496861ec163ceb021a3749947a2074089151779f41a549a340123fdb2a713c"),
    "held-d": (1024, "0fd165a883dc55701511ac540b975ebd06365721eb4b6c97086792c0f803d223", "684f52463e1390972a323d89e3adbc157fffd718c0dbfd190fd310b6fafe0e78"),
}
CASES = g2.CASES + tuple(HELD)
ARMS = ("S", "O")
FACTOR = 2.0  # the factor of PR-MLX-2's gates 1 and 2


def offset_and_shape(x, r):
    """(offset, shape error) of one row against R32's."""
    diff = x.astype(np.float64) - r.astype(np.float64)
    if not np.isfinite(diff).all():
        raise g2.Refused("a logit is not finite")
    offset = math.fsum(diff.tolist()) / diff.size
    return offset, math.fsum(np.abs(diff - offset).tolist()) / diff.size


def shape_bound(shape_s, shape_o):
    """Gate 1a's bound at a position, from the two half-precision arms."""
    return FACTOR * max(shape_s, shape_o)


def offset_bounds(rows):
    """(B_max, B_avg) of one checkpoint. rows: (case, position, arm, offset). Takes the nine PR-MLX-2
    cases only and refuses anything but all 33 positions of each under both arms."""
    used = {(c, p, a): o for c, p, a, o in rows if c in g2.CASES}
    want = {(c, p, a) for c in g2.CASES for p in range(g2.ROWS) for a in ARMS}
    if set(used) != want:
        raise g2.Refused("the calibration does not hold every position of the nine cases once")
    mean = {a: math.fsum(abs(o) for (_, _, b), o in used.items() if b == a) / (len(g2.CASES) * g2.ROWS) for a in ARMS}
    return FACTOR * max(abs(o) for o in used.values()), FACTOR * max(mean.values())


def write_cases(old, held_dir, out):
    g2.read_cases(old)  # refuses a case file that is not PR-MLX-2's
    body = g2.read_text(old).split("\ncase ", 1)[1]
    lines = ["PR-MLX-3 cases", "source_cases_sha256 " + g2.sha256_file(old)]
    held = []
    for name, (n, text_sha, ids_sha) in HELD.items():
        for ext, want in ((".txt", text_sha), (".u32", ids_sha)):
            got = g2.sha256_file(os.path.join(held_dir, name + ext))
            if got != want:
                raise g2.Refused("%s%s is not the committed one (sha256=%s)" % (name, ext, got))
        ids = np.fromfile(os.path.join(held_dir, name + ".u32"), dtype="<u4")
        if ids.size != n:
            raise g2.Refused("%s holds %d ids, expected %d" % (name, ids.size, n))
        held += ["case " + name, "ids %d %s" % (n, " ".join(str(int(t)) for t in ids)), "end"]
    g2.write_text(out, "\n".join(lines) + "\ncase " + body + "\n".join(held) + "\n")


def read_cases(path):
    _, cases, _ = g2.parse_blocks(path, "PR-MLX-3 cases")
    if tuple(cases) != CASES:
        raise g2.Refused("the case file does not hold the thirteen cases in order")
    out = {}
    for name in CASES:
        v = g2.ints(cases[name]["ids"])
        if v[0] != len(v) - 1 or v[0] == 0 or (name in HELD and v[0] != HELD[name][0]):
            raise g2.Refused("case %s: the id count is wrong" % name)
        out[name] = v[1:]
    return out


def read_rows(path):
    lines = g2.read_text(path).splitlines()
    names = lines[0].split("\t")
    return [dict(zip(names, line.split("\t"), strict=True)) for line in lines[1:]]


def summary(rows):
    """What the arms' rows say, per checkpoint. The bounds come from the nine cases; the held-out
    prompts are read against them and move nothing."""
    out = []
    for label in ("8bit", "4bit"):
        mine = [r for r in rows if r["label"] == label]
        if len(mine) != len(CASES) * g2.ROWS * len(ARMS):
            raise g2.Refused("%s: %d rows, expected %d" % (label, len(mine), len(CASES) * g2.ROWS * len(ARMS)))
        b_max, b_avg = offset_bounds([(r["case"], int(r["pos"]), r["arm"], float(r["offset"])) for r in mine])
        out.append("%s  B_max %.6f  B_avg %.6f" % (label, b_max, b_avg))
        at = {(r["case"], int(r["pos"]), r["arm"]): r for r in mine}
        for part, names in (("nine cases", g2.CASES), ("held-out", tuple(HELD))):
            keys = [(c, p) for c in names for p in range(g2.ROWS)]
            for a in ARMS:
                off = [abs(float(at[c, p, a]["offset"])) for c, p in keys]
                over = [k for k, o in zip(keys, off) if o > b_max]
                other = ARMS[1 - ARMS.index(a)]
                alone = [k for k in keys if float(at[(*k, a)]["shape"]) > FACTOR * float(at[(*k, other)]["shape"])]
                out.append(
                    "  %s, arm %s: |offset| mean %.6f max %.6f; over B_max %d of %d; mean within B_avg %s; "
                    "shape error over twice the other arm's alone %d"
                    % (part, a, math.fsum(off) / len(off), max(off), len(over), len(keys),
                       "yes" if math.fsum(off) / len(off) <= b_avg else "NO", len(alone))
                )
            bound = sorted(shape_bound(*(float(at[c, p, a]["shape"]) for a in ARMS)) for c, p in keys)
            decided = sum(at[(*k, "S")]["decided"] == "yes" for k in keys)
            out.append("  %s: gate 1a bound min %.6f median %.6f max %.6f; decided %d of %d"
                       % (part, bound[0], bound[len(bound) // 2], bound[-1], decided, len(keys)))
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) == 4 and argv[0] == "cases":
        write_cases(*argv[1:])
        read_cases(argv[3])
    elif len(argv) == 3 and argv[0] == "bounds":
        g2.write_text(argv[2], summary(read_rows(argv[1])))
        print(g2.read_text(argv[2]), end="")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except g2.Refused as e:
        print("refused: %s" % e, file=sys.stderr)
        sys.exit(2)
