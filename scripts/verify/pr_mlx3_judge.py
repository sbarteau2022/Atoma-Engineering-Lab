"""The judge of PR-MLX-3 (ONE_MIND.md section 6).

Provenance: written for this repository from the frozen block PR-MLX-3, 2026-12-16. What the block takes
from PR-MLX-2 is taken from pr_mlx2.py (gates 2 to 4, the ids, the file readers); the offset, the shape error,
the bounds and the case file come from pr_mlx3.py. Neither file is edited or copied. Consumers:
sandbox/mlx-executor/parity/reference.py (modes mlx3 and mlx3-standin) and evidence/m1/mlx3/run/run.sh.

Python is the reference and the check only. Nothing here is inside the model boundary.

Subcommands (python -I -B):
  judge   <cases file> <label>-reference3.txt <reference f32 dir> <ours dir A> <ours dir B> <label> <out report>
  verdict <report of one checkpoint> <report of the other>
Exit status: 0 pass, 1 fail, 2 refused (an input is not what it claims).

FILES. Ours is as pr_mlx2.py's head says, with `PR-MLX-3 ours` as first line and thirteen cases. The reference
is <label>-reference3.txt with the .R32, .S and .O.f32 files of each case. Its `pos` lines, the near ties and
their candidates among them, are the output of `reference_pos`; the judge recomputes each line from the three
files and refuses a text that differs by a character.

READINGS FIXED HERE, before any run of ours, where the block leaves a detail open:
  - The bounds of gate 1b are computed from the committed rows of the calibration, whose sha256 is fixed below,
    and not from the six-figure values the block prints. A bound is met when it is reached exactly.
  - Gate 5 is read in each part alone. Gate 7 is of p1-64 and chat-b02, both old cases, and decides no part.
  - The order of logits, "our largest id", the ten largest and the exact sums are as in pr_mlx2.py.
"""
import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g3 = _load("pr_mlx3")
g2 = g3.g2
Refused = g2.Refused
CASES, FED, ROWS, JOINT = g3.CASES, g2.FED, g2.ROWS, g2.JOINT
PARTS = (("old", g2.CASES), ("held-out", tuple(g3.HELD)))
# The committed case file and calibration rows: evidence/m1/mlx3/cases-mlx3.txt and calibration/rows.tsv.
CASES_SHA256 = "ca8c13dfc811e56450ef5043e36aaaf6daceb88e76204c7a62a786d7b9ceb864"
ROWS_SHA256 = "37206b8ab6a6f07f8d057a9377660720ad3653988858438f1a89976f02d9762e"
ROWS_TSV = os.path.join(HERE, "..", "..", "evidence", "m1", "mlx3", "calibration", "rows.tsv")
# The files a verdict depends on: this one and the two it loads.
JUDGE_FILES = ("pr_mlx3_judge.py", "pr_mlx3.py", "pr_mlx2.py")


def judge_sha256():
    return ",".join(g2.sha256_file(os.path.join(HERE, f)) for f in JUDGE_FILES)


def read_cases(path):
    if g2.sha256_file(path) != CASES_SHA256:
        raise Refused("%s is not the committed case file of PR-MLX-3" % path)
    return g3.read_cases(path)


def bounds_1b(label):
    """(B_max, B_avg) of a checkpoint, by the block's rule on the committed calibration rows."""
    if g2.sha256_file(ROWS_TSV) != ROWS_SHA256:
        raise Refused("the calibration rows are not the committed ones")
    rows = [r for r in g3.read_rows(ROWS_TSV) if r["label"] == label]
    return g3.offset_bounds([(r["case"], int(r["pos"]), r["arm"], float(r["offset"])) for r in rows])


def position(r, s, o):
    """What the references alone say of one position: pr_mlx2.py's quantities and gate 1a's bound."""
    q = g2.ref_position(r, s, o)
    q["shape_bound"] = g3.shape_bound(g3.offset_and_shape(s, r)[1], g3.offset_and_shape(o, r)[1])
    return q


def gates(x, r, q, token, b_max):
    """The gates read at one position, for ours or for an arm of the reference."""
    g = g2.gates_position(x, r, q, token)
    offset, shape = g3.offset_and_shape(x, r)
    return {
        "offset": offset, "shape": shape, "worst": g["worst"], "1a": shape <= q["shape_bound"],
        "1b": abs(offset) <= b_max, "2": g["g2"], "3": g["g3"], "4": g["g4"],
    }


PER_POSITION = ("1a", "1b", "2", "3", "4")


def reference_pos(row, r, s, o, b_max):
    """(the position's quantities, its line in the reference text)."""
    q = position(r, s, o)
    text = "pos %d shape_bound %.17g d %.17g m %.17g top1 %d top2 %d gap %.17g decided %s candidates %s must10 %s" % (
        row, q["shape_bound"], q["d"], q["m"], q["top1"], q["top2"], q["gap"], "yes" if q["decided"] else "no",
        ",".join(map(str, q["candidates"])), ",".join(map(str, q["must10"])) or "none",
    )
    for arm, x in (("S", s), ("O", o)):
        token = g2.lowest_argmax(x)
        g = gates(x, r, q, token, b_max)
        text += " %s token %d offset %.17g shape %.17g worst %.17g gates %s" % (
            arm, token, g["offset"], g["shape"], g["worst"], "".join("1" if g[k] else "0" for k in PER_POSITION))
    return q, text


def read_ours(directory, label, cases_sha, vocab):
    path = "%s/%s-ours.txt" % (directory, label)
    head, cases, extra = g2.parse_blocks(path, "PR-MLX-3 ours")
    for key in ("checkpoint_label", "weights_digest", "setting", "commit", "cases_sha256", "vocab"):
        if key not in head:
            raise Refused("%s states no %s" % (path, key))
    for key, want in (("checkpoint_label", label), ("cases_sha256", cases_sha), ("vocab", str(vocab))):
        if head[key] != want:
            raise Refused("%s states another %s (got=%s, expected=%s)" % (path, key, head[key], want))
    if tuple(cases) != CASES:
        raise Refused("%s does not hold the thirteen cases in order" % path)
    fed, sha = {}, {}
    for name in CASES:
        fed[name] = g2.ints(cases[name]["fed32"])
        if len(fed[name]) != FED or any(t < 0 or t >= vocab for t in fed[name]):
            raise Refused("%s: case %s does not hold 32 ids of the vocabulary" % (path, name))
        sha[name] = cases[name]["OURS_sha256"]
        if g2.sha256_file("%s/%s-%s.OURS.f32" % (directory, label, name)) != sha[name]:
            raise Refused("%s: the logits of %s are not the ones the run recorded" % (path, name))
    joint = {t[1]: t[3] for t in (line.split() for line in extra) if len(t) == 4 and t[2] == "JOINT_sha256"}
    for name in JOINT:
        if name not in joint:
            raise Refused("%s records no joint run of %s" % (path, name))
        if g2.sha256_file("%s/%s-%s.JOINT.f32" % (directory, label, name)) != joint[name]:
            raise Refused("%s: the joint logits of %s are not the ones the run recorded" % (path, name))
    return {"head": head, "fed": fed, "sha": sha, "joint": joint, "path": path}


def part_gates(rows, same, b_avg):
    """The gates of one part from its positions alone. rows: (decided, gates) per position."""
    n = len(rows)
    failed = {k: sum(not g[k] for _, g in rows) for k in PER_POSITION}
    average = math.fsum(abs(g["offset"]) for _, g in rows) / n
    decided = sum(d for d, _ in rows)
    names = {
        "1a": "1a shape error", "1b": "1b offset at every position", "2": "2 error where it matters",
        "3": "3 the token", "4": "4 the top ten",
    }
    out = [(names[k], failed[k] == 0, "%d of %d positions fail" % (failed[k], n)) for k in PER_POSITION]
    out.insert(2, ("1b offset on average", average <= b_avg, "mean %.17g bound %.17g" % (average, b_avg)))
    out.append(("5 same twice", same, "logits and ids of A and B %s" % ("equal" if same else "DIFFER")))
    out.append(("6 not empty", 2 * decided >= n, "%d of %d positions decided" % (decided, n)))
    return out


def judge(cases_path, ref_txt, ref_dir, dir_a, dir_b, label, out_path):
    read_cases(cases_path)
    b_max, b_avg = bounds_1b(label)
    rhead, rcases, _ = g2.parse_blocks(ref_txt, "PR-MLX-3 reference")
    for key, want in (("checkpoint_label", label), ("cases_sha256", CASES_SHA256), ("R32_output_dtype", g2.R32_DTYPE)):
        if rhead.get(key) != want:
            raise Refused("the reference states another %s (got=%s, expected=%s)" % (key, rhead.get(key), want))
    if tuple(rcases) != CASES:
        raise Refused("the reference does not hold the thirteen cases in order")
    vocab = int(rhead["vocab"])
    a = read_ours(dir_a, label, CASES_SHA256, vocab)
    b = read_ours(dir_b, label, CASES_SHA256, vocab)
    if rhead.get("ours_sha256") != g2.sha256_file(a["path"]):
        raise Refused("the reference was not computed on the ids of run A")
    for key in ("weights_digest", "setting", "commit"):
        if a["head"][key] != b["head"][key]:
            raise Refused("runs A and B differ in %s" % key)

    out = ["PR-MLX-3 judgement", "checkpoint_label " + label]
    out += ["%s %s" % (key, a["head"][key]) for key in ("weights_digest", "setting", "commit")]
    out += [
        "judge_sha256 " + judge_sha256(), "cases_sha256 " + CASES_SHA256, "calibration_sha256 " + ROWS_SHA256,
        "reference_sha256 " + g2.sha256_file(ref_txt),
        "ours_A_sha256 " + g2.sha256_file(a["path"]), "ours_B_sha256 " + g2.sha256_file(b["path"]),
        "B_max %.17g" % b_max, "B_avg %.17g" % b_avg,
    ]
    read = {}
    for name in CASES:
        if g2.ints(rcases[name]["fed32"]) != a["fed"][name]:
            raise Refused("case %s: the reference fed other ids than ours chose" % name)
        ref = {}
        for kind in ("R32", "S", "O"):
            path = "%s/%s-%s.%s.f32" % (ref_dir, label, name, kind)
            if g2.sha256_file(path) != rcases[name].get(kind + "_sha256"):
                raise Refused("case %s: the %s logits are not the ones the reference recorded" % (name, kind))
            ref[kind] = g2.load_rows(path, vocab)
        x = g2.load_rows("%s/%s-%s.OURS.f32" % (dir_a, label, name), vocab)
        if len(rcases[name]["pos"]) != ROWS:
            raise Refused("case %s: the reference holds %d positions" % (name, len(rcases[name]["pos"])))
        out.append("case " + name)
        read[name] = []
        for row in range(ROWS):
            r = ref["R32"][row]
            q, text = reference_pos(row, r, ref["S"][row], ref["O"][row], b_max)
            if "pos " + rcases[name]["pos"][row] != text:
                raise Refused("case %s row %d: the reference text is not what its logits give" % (name, row))
            token = g2.our_token(x[row], row, a["fed"][name])
            g = gates(x[row], r, q, token, b_max)
            read[name].append((q["decided"], g))
            out.append(
                "pos %d decided %s token %d shape %.17g bound %.17g offset %.17g worst %.17g bound %.17g %s" % (
                    row, "yes" if q["decided"] else "no", token, g["shape"], q["shape_bound"], g["offset"],
                    g["worst"], 2.0 * q["d"], " ".join("%s %s" % (k, "ok" if g[k] else "FAIL") for k in PER_POSITION)))
        out.append("end")

    passed = True
    for part, names in PARTS:
        same = all(a["fed"][n] == b["fed"][n] and a["sha"][n] == b["sha"][n] for n in names)
        result = part_gates([p for n in names for p in read[n]], same, b_avg)
        for title, ok, detail in result:
            out.append("gate %s, %s: %s (%s)" % (title, part, "PASS" if ok else "FAIL", detail))
        good = all(ok for _, ok, _ in result)
        out.append("part_result %s %s" % (part, "PASS" if good else "FAIL"))
        passed = passed and good
    joint_same = all(run["joint"][n] == run["sha"][n] for run in (a, b) for n in JOINT)
    out.append("gate 7 two sequences in one plan: %s (decides server width only)"
               % ("bit-identical to solo" if joint_same else "DIFFERS from solo"))
    out.append("server_width %s" % ("2 or more" if joint_same else "1"))
    out.append("checkpoint_result %s" % ("PASS" if passed else "FAIL"))
    g2.write_text(out_path, "\n".join(out) + "\n")
    return passed


def verdict(paths):
    """One attention read: the judgements of both checkpoints, by this judge, of one run."""
    found = {}
    for p in paths:
        lines = g2.read_text(p).splitlines()
        if not lines or lines[0] != "PR-MLX-3 judgement":
            raise Refused("%s is not a judgement of PR-MLX-3" % p)
        f = dict(l.partition(" ")[::2] for l in lines if " " in l and not l.startswith(("pos", "gate", "part_result")))
        label = f.get("checkpoint_label")
        if label not in g2.WEIGHTS_DIGEST or label in found:
            raise Refused("a verdict needs one judgement of 8bit and one of 4bit (got=%s)" % label)
        for key, want in (
            ("weights_digest", g2.WEIGHTS_DIGEST[label]), ("judge_sha256", judge_sha256()),
            ("cases_sha256", CASES_SHA256), ("calibration_sha256", ROWS_SHA256),
        ):
            if f.get(key) != want:
                raise Refused("%s states another %s (got=%s, expected=%s)" % (p, key, f.get(key), want))
        parts = dict(l.rsplit(" ", 1) for l in lines if l.startswith("part_result "))
        if set(parts) != {"part_result " + part for part, _ in PARTS}:
            raise Refused("%s does not hold a result for each part" % p)
        f["parts"] = parts
        found[label] = f
    if set(found) != set(g2.WEIGHTS_DIGEST):
        raise Refused("a verdict needs the judgements of both checkpoints (got=%s)" % sorted(found))
    if len({(f["setting"], f["commit"]) for f in found.values()}) != 1:
        raise Refused("the two judgements are of different settings or commits")
    ok = True
    for label, f in found.items():
        good = f.get("checkpoint_result") == "PASS" and set(f["parts"].values()) == {"PASS"}
        ok = ok and good
        print("%s %s %s (%s)" % (label, f["setting"], "PASS" if good else "FAIL",
                                  ", ".join("%s %s" % (p, f["parts"]["part_result " + p]) for p, _ in PARTS)))
    print("PR-MLX-3 %s" % ("PASS" if ok else "FAIL"))
    return ok


def main(argv):
    try:
        if len(argv) == 9 and argv[1] == "judge":
            return 0 if judge(*argv[2:9]) else 1
        if len(argv) == 4 and argv[1] == "verdict":
            return 0 if verdict(argv[2:]) else 1
    except Refused as e:
        print("pr_mlx3_judge: refused: %s" % e, file=sys.stderr)
        return 2
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
