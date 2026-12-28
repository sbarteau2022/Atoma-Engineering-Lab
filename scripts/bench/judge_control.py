"""MLX's own kernels through PR-MLX-3's judge (PR-JUDGE-CONTROL, evidence/metal4/judge-control/PREREG.txt).
Provenance: written in this repository, 2026-12-28. Every quantity, bound and gate is pr_mlx3_judge.py's, unchanged; the logits
under test are mlx-lm's instead of ours. Run after reference.py mlx3, on its files and its ids.
Usage: python -I -B judge_control.py <checkpoint dir> <cases file> <ours dir A> <reference dir> <label> <out report>"""
import importlib.util
import os
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
spec = importlib.util.spec_from_file_location("judge", os.path.join(ROOT, "scripts", "verify", "pr_mlx3_judge.py"))
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

# name: (copies of the sequence computed together, tokens of the prompt a piece). The last token of a prompt goes alone.
ARMS = {"one": (1, 2048), "two": (2, 2048), "eight": (8, 2048), "one-64": (1, 64), "one-512": (1, 512), "eight-64": (8, 64)}


def rows_of(model, ids, fed, copies, piece):
    cache = make_prompt_cache(model)
    for at in range(0, len(ids) - 1, piece):
        model(mx.array([ids[at:min(at + piece, len(ids) - 1)]] * copies), cache=cache)
        mx.eval([c.state for c in cache])
    rows, same = [], True
    for t in [ids[-1], *fed]:
        v = model(mx.array([[t]] * copies), cache=cache)[:, -1, :].astype(mx.float32)
        mx.eval(v)
        same = same and mx.all(v == v[:1]).item()
        rows.append(np.array(v[0]))
    return rows, same


ckpt, cases_path, ours_dir, ref_dir, label, out_path = sys.argv[1:7]
cases = g.read_cases(cases_path)
b_max, b_avg = g.bounds_1b(label)
_, ref_cases, _ = g.g2.parse_blocks("%s/%s-reference3.txt" % (ref_dir, label), "PR-MLX-3 reference")
model, _ = load(ckpt)
out, read, twins = ["PR-JUDGE-CONTROL " + label], {a: {} for a in ARMS}, {a: True for a in ARMS}
for name in g.CASES:
    fed = g.g2.ints(ref_cases[name]["fed32"])
    vocab = os.path.getsize("%s/%s-%s.R32.f32" % (ref_dir, label, name)) // (4 * g.ROWS)
    ref = {k: g.g2.load_rows("%s/%s-%s.%s.f32" % (ref_dir, label, name, k), vocab) for k in ("R32", "S", "O")}
    found = {a: rows_of(model, list(cases[name]), fed, *how) for a, how in ARMS.items()}
    found["ours"] = (g.g2.load_rows("%s/%s-%s.OURS.f32" % (ours_dir, label, name), vocab), True)
    for arm, (rows, same) in found.items():
        twins[arm] = twins.get(arm, True) and same
        read.setdefault(arm, {})[name] = []
        for row in range(g.ROWS):
            r = ref["R32"][row]
            q = g.position(r, ref["S"][row], ref["O"][row])
            token = g.g2.our_token(rows[row], row, fed) if arm == "ours" else g.g2.lowest_argmax(rows[row])
            x = g.gates(rows[row], r, q, token, b_max)
            read[arm][name].append((q["decided"], x))
            if not all(x[k] for k in g.PER_POSITION):
                out.append("miss %s case %s pos %d worst %.6f of its bound, failed %s" % (
                    arm, name, row, x["worst"] / (2 * q["d"]), " ".join(k for k in g.PER_POSITION if not x[k])))
            x["over"] = x["worst"] / (2 * q["d"])
    mx.clear_cache()
    print("case", name, flush=True)
for arm, by_case in read.items():
    ok = True
    for part, names in g.PARTS:
        # Gate 5 (the same twice) is ours alone to answer; it is given as met.
        for title, good, detail in g.part_gates([p for n in names for p in by_case[n]], True, b_avg):
            ok = ok and good
            if not good:
                out.append("gate %s, %s, %s: FAIL (%s)" % (arm, title, part, detail))
    over = sorted(p["over"] for c in by_case.values() for _, p in c)
    out.append("arm %-9s %s: gate 2 missed at %d of %d, worst over bound mean %.4f, largest %s; copies alike %s" % (
        arm, "PASS" if ok else "FAIL", sum(not p["2"] for c in by_case.values() for _, p in c), len(over),
        sum(over) / len(over), " ".join("%.3f" % v for v in over[:-4:-1]), twins[arm]))
open(out_path, "w").write("\n".join(out) + "\n")
print("\n".join(out))
