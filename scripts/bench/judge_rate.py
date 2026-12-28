"""How often each set of kernels misses PR-MLX-3's gate 2 (PR-JUDGE-RATE, evidence/metal4/judge-rate/PREREG.txt).
Provenance: written in this repository, 2026-12-28. The bound is pr_mlx3_judge.py's, unchanged; `fast` computes its gates over a
whole case at once and is held against the judge's own functions on the first case of every part.
Usage (python -I -B): judge_rate.py prompts <checkpoint> <dolly jsonl> <out cases> <first rank> <count>
                      judge_rate.py feed <checkpoint> <cases> <out dir>
                      judge_rate.py part <checkpoint> <cases> <feed dir> <label> <out tsv> <arm=dir of parity fed> ...
                      judge_rate.py read <tsv> ..."""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
spec = importlib.util.spec_from_file_location("judge", os.path.join(ROOT, "scripts", "verify", "pr_mlx3_judge.py"))
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
FED, ROWS, TOP = g.FED, g.ROWS, g.g2.TOP
SEED = b"PR-JUDGE-RATE"
KEYS = ("1a", "1b", "2", "3", "4")
MLX = {"mlx8": (8, 64), "mlx1": (1, 64)}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def prompts(ckpt, data, out, first, count):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ckpt)

    def chat(text):
        return tok.encode("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                          add_special_tokens=False)

    # chat-b02 of the committed case file: the template is the one the judge's cases use.
    assert chat("Hello") == [248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
    texts = {}
    for line in open(data, encoding="utf-8"):
        r = json.loads(line)
        text = r["instruction"].strip() + ("\n\n" + r["context"].strip() if r["context"].strip() else "")
        texts[hashlib.sha256(SEED + b"\0" + text.encode()).hexdigest()] = text
    kept = []
    for key in sorted(texts):
        ids = chat(texts[key])
        if 16 <= len(ids) <= 512:
            kept.append(ids)
            if len(kept) == first + count:
                break
    assert len(kept) == first + count
    body = ["PR-VERIFY-M-1 development cases"]
    for n, ids in enumerate(kept[first:], first):
        body += ["case r%04d" % n, "ids %d %s" % (len(ids), " ".join(map(str, ids))), "end"]
    open(out, "w").write("\n".join(body) + "\n")
    print("data_sha256", sha(data), "texts", len(texts))
    print("cases_sha256", sha(out), "ranks", first, "to", first + count - 1, "ids", sum(map(len, kept[first:])))


def read_cases(path):
    lines, out = open(path).read().splitlines(), {}
    assert lines[0] == "PR-VERIFY-M-1 development cases"
    for i, line in enumerate(lines):
        if line.startswith("case "):
            v = [int(t) for t in lines[i + 1].split()[1:]]
            assert v[0] == len(v) - 1
            out[line[5:]] = v[1:]
    return out


def models(ckpt, half):
    import mlx.core as mx
    from mlx.utils import tree_map
    from mlx_lm import load

    model32, _ = load(ckpt)
    model32.update(tree_map(lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p,
                            model32.parameters()))
    mx.eval(model32.parameters())
    model = load(ckpt)[0] if half else None
    return mx, model32, model


def run(mx, model, ids, fed, copies, piece):
    """Logits after the prompt (its last id alone) and after each fed id, of the first of `copies` equal rows. No `fed`: greedy."""
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    for at in range(0, len(ids) - 1, piece):
        model(mx.array([ids[at:min(at + piece, len(ids) - 1)]] * copies), cache=cache)
        mx.eval([c.state for c in cache])
    rows, chosen, t = [], [], ids[-1]
    for n in range(ROWS):
        v = model(mx.array([[t]] * copies), cache=cache)[0, -1, :].astype(mx.float32)
        mx.eval(v)
        rows.append(np.array(v))
        t = fed[n] if fed and n < FED else int(np.argmax(rows[-1]))
        chosen.append(t)
    return np.stack(rows), chosen[:FED]


def feed(ckpt, cases_path, out):
    """The 32 ids fed to every arm: greedy by the float32 reference, so that no arm under test chooses them."""
    mx, model32, _ = models(ckpt, False)
    body = ["PR-IEX-1 G32", "cases_sha256 " + sha(cases_path)]
    for name, ids in read_cases(cases_path).items():
        body += ["case " + name, "fed32 " + " ".join(map(str, run(mx, model32, ids, None, 1, 512)[1])), "end"]
        mx.clear_cache()
    open(out + "/fed.txt", "w").write("\n".join(body) + "\n")


def fast_ref(r, s, o):
    r, s, o = (a.astype(np.float64) for a in (r, s, o))
    heads = np.empty((ROWS, 64), dtype=np.int64)
    for n in range(ROWS):
        edge = np.partition(r[n], -64)[-64]
        ids = np.flatnonzero(r[n] >= edge)
        heads[n] = ids[np.argsort(-r[n][ids], kind="stable")][:64]
    top = np.take_along_axis(r, heads, 1)
    d = np.maximum(*(np.abs(np.take_along_axis(a, heads, 1) - top).max(1) for a in (s, o)))
    return {"r": r, "heads": heads, "top": top, "d": d, "shape": 2.0 * np.maximum(offset_shape(s, r)[1], offset_shape(o, r)[1])}


def offset_shape(x, r):
    diff = x - r
    off = diff.mean(1)
    return off, np.abs(diff - off[:, None]).mean(1)


def fast(x, q, b_max):
    x = x.astype(np.float64)
    worst = np.abs(np.take_along_axis(x, q["heads"], 1) - q["top"]).max(1)
    off, shape = offset_shape(x, q["r"])
    m, first = 4.0 * q["d"], q["top"][:, 0]
    token = x.argmax(1)
    out = {"1a": shape <= q["shape"], "1b": np.abs(off) <= b_max, "2": worst <= 2.0 * q["d"]}
    out["3"] = first - q["r"][np.arange(ROWS), token] <= m
    must = q["top"][:, :10] - q["top"][:, 10:11] > m[:, None]
    out["4"] = np.array([all((x[n] > x[n][i]).sum() < 10 for i in q["heads"][n, :10][must[n]]) for n in range(ROWS)])
    return worst, out


def same_as_judge(x, r, s, o, q, b_max):
    worst, out = fast(x, q, b_max)
    for n in range(ROWS):
        p = g.position(r[n], s[n], o[n])
        j = g.gates(x[n], r[n], p, g.g2.lowest_argmax(x[n]), b_max)
        assert p["d"] == q["d"][n] and j["worst"] == worst[n], (n, p["d"], q["d"][n], j["worst"], worst[n])
        assert all(bool(out[k][n]) == j[k] for k in KEYS), (n, j, {k: out[k][n] for k in KEYS})


def part(ckpt, cases_path, feed_dir, label, out, *dirs):
    mx, model32, model = models(ckpt, True)
    fed_of, name = {}, None
    for line in open(feed_dir + "/fed.txt"):
        head, _, rest = line.strip().partition(" ")
        if head == "case":
            name = rest
        elif head == "fed32":
            fed_of[name] = [int(t) for t in rest.split()]
    b_max, _ = g.bounds_1b(label)
    ours = dict(d.split("=") for d in dirs)
    lines, first = [], True
    for name, ids in read_cases(cases_path).items():
        fed = fed_of[name]
        # As reference.py mlx3: R32 and O in one pass, S token by token from the start.
        r, o = (np.array(m(mx.array([ids + fed]))[0, len(ids) - 1:, :].astype(mx.float32)) for m in (model32, model))
        s, _ = run(mx, model, ids, fed, 1, 1)
        q = fast_ref(r, s, o)
        arms = {a: run(mx, model, ids, fed, *how)[0] for a, how in MLX.items()}
        for a, d in ours.items():
            arms[a] = np.fromfile("%s/ours-%s.f32" % (d, name), dtype="<f4").reshape(ROWS, -1)
        for a, x in arms.items():
            if first:
                same_as_judge(x, r, s, o, q, b_max)
            worst, ok = fast(x, q, b_max)
            for n in range(ROWS):
                lines.append("%s\t%s\t%d\t%s\t%.17g\t%.17g\t%s" % (
                    label, name, n, a, worst[n], q["d"][n], "".join("1" if ok[k][n] else "0" for k in KEYS)))
        first = False
        mx.clear_cache()
    open(out, "a").write("\n".join(lines) + "\n")
    print("part", label, cases_path, "held to the judge on its first case", flush=True)


def read(paths):
    """The reading fixed in PREREG.txt."""
    rows = {}
    for line in (l for p in paths for l in open(p)):
        label, name, pos, arm, worst, d, ok = line.rstrip("\n").split("\t")
        rows.setdefault((label, name), {}).setdefault(arm, {})[int(pos)] = (float(worst), float(d), ok)
    keys, arms = sorted(rows), sorted(next(iter(rows.values())))
    assert all(sorted(c) == arms and all(len(v) == ROWS for v in c.values()) for c in rows.values())
    miss = {a: np.array([sum(v[2][2] == "0" for v in rows[k][a].values()) for k in keys]) for a in arms}
    log = {a: np.array([np.mean([np.log(v[0]) for v in rows[k][a].values()]) for k in keys]) for a in arms}
    label = np.array([k[0] for k in keys])
    for part in ("8bit", "4bit", "both"):
        at = np.flatnonzero((label == part) | (part == "both"))
        if not at.size:
            continue
        print("%s: %d prompts, %d positions an arm" % (part, at.size, at.size * ROWS))
        for a in arms:
            over = sorted((v[0] / (2 * v[1]) for i in at for v in rows[keys[i]][a].values()), reverse=True)
            other = [sum(v[2][n] == "0" for i in at for v in rows[keys[i]][a].values()) for n in (0, 1, 3, 4)]
            print("  %-5s gate 2 missed %4d (%.4f %%), in %d prompts; error over bound mean %.4f, largest %s; gates 1a 1b 3 4 missed %s" % (
                a, miss[a][at].sum(), 100 * miss[a][at].sum() / (at.size * ROWS), (miss[a][at] > 0).sum(),
                sum(over) / len(over), " ".join("%.3f" % v for v in over[:5]), other))
        rng = np.random.default_rng(20261228)
        # Prompts are drawn whole; with both widths, a prompt's two rows are drawn together.
        names = sorted({keys[i][1] for i in at})
        group = np.array([names.index(keys[i][1]) for i in at])
        draws = rng.multinomial(len(names), [1 / len(names)] * len(names), size=10000)[:, group]
        for a, b in (("ours", "mlx8"), ("ours", "mlx1"), ("ours", "main"), ("main", "mlx8"), ("mlx8", "mlx1")):
            if a not in arms or b not in arms:
                continue
            x, y = draws @ miss[a][at], draws @ miss[b][at]
            ratio = np.quantile((x + 0.5) / (y + 0.5), (0.025, 0.975))
            err = np.quantile(np.exp(draws @ (log[a] - log[b])[at] / draws.sum(1)), (0.025, 0.975))
            print("  %s over %s: misses %.3f (95 %%: %.3f to %.3f); size of the error %.4f (95 %%: %.4f to %.4f)" % (
                a, b, (miss[a][at].sum() + 0.5) / (miss[b][at].sum() + 0.5), *ratio,
                np.exp((log[a] - log[b])[at].mean()), *err))


if __name__ == "__main__":
    a = sys.argv[2:]
    {"prompts": lambda: prompts(a[0], a[1], a[2], int(a[3]), int(a[4])), "feed": lambda: feed(*a), "part": lambda: part(*a),
     "read": lambda: read(a)}[sys.argv[1]]()
