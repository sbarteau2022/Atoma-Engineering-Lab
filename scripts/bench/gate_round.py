"""Does rounding the recurrent layer's output gate once lower main's error and its misses? (PR-GATE-ROUND,
evidence/metal4/gate-round/PREREG.txt). Provenance: written in this repository, 2026-12-28; prompts, feed, bound and the emulation of
main in mlx-lm are miss_cause.py's.
Arms: main, fix (main with the one change) and mlx (mlx-lm as it is, one copy, pieces of 64).
Usage (python -I -B): gate_round.py part <checkpoint> <cases> <feed dir> <label> <out tsv> <dir of main> <dir of fix>
                      gate_round.py machinery|read <tsv> ..."""
import importlib.util
import os
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("cause", os.path.join(os.path.dirname(os.path.abspath(__file__)), "miss_cause.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
ROWS, ARMS = c.ROWS, ("main", "fix", "mlx")


def part(ckpt, cases_path, feed_dir, label, out, main_dir, fix_dir):
    mx, model32, model = c.models(ckpt, True)
    c.swap(mx)
    fed_of, name = {}, None
    for line in open(feed_dir + "/fed.txt"):
        head, _, rest = line.strip().partition(" ")
        if head == "case":
            name = rest
        elif head == "fed32":
            fed_of[name] = [int(t) for t in rest.split()]
    b_max, _ = c.g.bounds_1b(label)
    lines, first = [], True
    for name, ids in c.read_cases(cases_path).items():
        fed = fed_of[name]
        r = np.array(model32(mx.array([ids + fed]))[0, len(ids) - 1:, :].astype(mx.float32))
        o = np.array(model(mx.array([ids + fed]))[0, len(ids) - 1:, :].astype(mx.float32))
        s = c.run(mx, model, ids, fed, 1)[0]
        q = c.fast_ref(r, s, o)
        x = {a: np.fromfile("%s/ours-%s.f32" % (d, name), dtype="<f4").reshape(ROWS, -1) for a, d in (("main", main_dir), ("fix", fix_dir))}
        x["mlx"] = c.run(mx, model, ids, fed, 64)[0]
        same = "--"
        if first:
            # Main's other choices put into mlx-lm must give each arm's bits, or the arm is not what it is called.
            c.same_as_judge(x["mlx"], r, s, o, q, b_max)
            same = "".join("%d" % np.array_equal(c.with_use(u, lambda: c.run(mx, model, ids, fed, 64, True))[0], x[a])
                           for a, u in (("main", "111"), ("fix", "110")))
        for a in ARMS:
            worst, _ = c.fast(x[a], q, b_max)
            for n in range(ROWS):
                lines.append("%s\t%s\t%d\t%s\t%.17g\t%.17g\t%s\t%d" % (label, name, n, a, worst[n], q["d"][n], same,
                                                                      np.array_equal(x[a][n], x["main"][n])))
        first = False
        mx.clear_cache()
    open(out, "a").write("\n".join(lines) + "\n")


def read(paths, machinery=False):
    """The reading fixed in PREREG.txt."""
    rows = {}
    for line in (l for p in paths for l in open(p)):
        label, name, pos, arm, worst, d, same, eq = line.rstrip("\n").split("\t")
        rows.setdefault((label, name), {}).setdefault(arm, {})[int(pos)] = (float(worst), float(d), same, eq)
    assert all(sorted(v) == sorted(ARMS) and all(len(p) == ROWS for p in v.values()) for v in rows.values())
    keys = sorted(rows)
    checked = [rows[k]["main"][0][2] for k in keys if rows[k]["main"][0][2] != "--"]
    print("emulation: cases checked %d, main's bits %d, fix's bits %d" % (
        len(checked), sum(v[0] == "1" for v in checked), sum(v[1] == "1" for v in checked)))
    print("fix has main's bits at %.4f of positions" % np.mean([p[3] == "1" for k in keys for p in rows[k]["fix"].values()]))
    if machinery:
        return
    label = np.array([k[0] for k in keys])
    at = {a: np.array([[rows[k][a][n][:2] for n in range(ROWS)] for k in keys]) for a in ARMS}
    for part in sorted(set(label)) + ["both"]:
        i = np.flatnonzero((label == part) | (part == "both"))
        names = sorted({keys[j][1] for j in i})
        group = np.array([names.index(keys[j][1]) for j in i])
        w = np.random.default_rng(20261228).multinomial(len(names), [1 / len(names)] * len(names), size=10000)[:, group]
        log = {a: np.log(np.maximum(at[a][i][:, :, 0], 1e-12)).mean(1) for a in ARMS}
        miss = {a: (at[a][i][:, :, 0] > 2 * at[a][i][:, :, 1]).sum(1) for a in ARMS}
        print("%s: %d prompts, %d positions an arm; misses %s" % (
            part, i.size, i.size * ROWS, " ".join("%s %d" % (a, miss[a].sum()) for a in ARMS)))
        for x, y in (("fix", "main"), ("fix", "mlx"), ("main", "mlx")):
            d = log[x] - log[y]
            print("  %s over %s: error %.4f (%.4f to %.4f)" % (x, y, np.exp(d.mean()), *np.exp(np.quantile(w @ d / w.sum(1), (0.025, 0.975)))),
                  "misses %.3f (%.3f to %.3f)" % ((miss[x].sum() + 0.5) / (miss[y].sum() + 0.5),
                                                *np.quantile((w @ miss[x] + 0.5) / (w @ miss[y] + 0.5), (0.025, 0.975))))


if __name__ == "__main__":
    a = sys.argv[2:]
    {"part": lambda: part(*a), "machinery": lambda: read(a, True), "read": lambda: read(a)}[sys.argv[1]]()
