"""What main does differently from mlx-lm that enlarges its error (PR-MISS-CAUSE, evidence/metal4/miss-cause/PREREG.txt).
Provenance: written in this repository, 2026-12-28; the prompts, the feed and the bound are PR-JUDGE-RATE's (judge_rate.py).
Four of main's choices are put into mlx-lm; an arm is named by its four bits, cut, gate, rec, out. Eight of the sixteen arms run, those
whose fourth bit is the first three's sum: mlx-lm as it is and all four together are among them, and each effect is read from four pairs.
  cut   the prompt's last id goes in with its piece and only that row meets the output matrix, not a step of its own
  gate  the decay's a + dt_bias and softplus in float32, not in the stored types
  rec   the recurrence by MLX's gated_delta_update, eight tokens a block, not by mlx-lm's packed kernel
  out   the recurrent layer's output gate silu(z) * norm in bfloat16, not in float32 and rounded once
Usage (python -I -B): miss_cause.py prompts <checkpoint> <dolly jsonl> <out cases> <first rank> <count>
                      miss_cause.py feed <checkpoint> <cases> <out dir>
                      miss_cause.py part <checkpoint> <cases> <feed dir> <label> <out tsv> <dir of parity fed>
                      miss_cause.py read <tsv> ..."""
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
ARMS = ["%d%d%d%d" % (c, a, r, c ^ a ^ r) for c in (0, 1) for a in (0, 1) for r in (0, 1)]
USE = {"gate": False, "rec": False, "out": False}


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


def swap(mx):
    """mlx-lm's recurrence with USE's choices; both off, it is mlx-lm's own function."""
    from functools import partial
    from mlx_lm.models import gated_delta, qwen3_5, qwen3_next

    own = gated_delta.gated_delta_update

    @partial(mx.compile, shapeless=True)
    def g32(a_log, a, dt_bias):
        a, dt_bias = a.astype(mx.float32), dt_bias.astype(mx.float32)
        return mx.exp(-(mx.exp(a_log.astype(mx.float32)) * mx.logaddexp(a + dt_bias, mx.array(0.0))))

    def update(q, k, v, a, b, a_log, dt_bias, state=None, mask=None, **more):
        if not (USE["gate"] or USE["rec"]):
            return own(q, k, v, a, b, a_log, dt_bias, state, mask, **more)
        assert mask is None and set(more) <= {"use_kernel"}
        g = (g32 if USE["gate"] else gated_delta.compute_g)(a_log, a, dt_bias)
        beta = mx.sigmoid(b)
        if state is None:
            state = mx.zeros((q.shape[0], v.shape[2], v.shape[3], q.shape[3]), dtype=mx.float32)
        if USE["rec"]:
            return tuple(mx.fast.gated_delta_update(q, k, v, g, beta, state))
        return gated_delta.gated_delta_kernel(q, k, v, g, beta, state)

    qwen3_5.gated_delta_update = update
    norm = qwen3_next.Qwen3NextRMSNormGated
    own_call = norm.__call__

    @partial(mx.compile, shapeless=True)
    def swiglu(z, x):
        return z * mx.sigmoid(z) * x

    def call(self, x, gate=None):
        if not USE["out"]:
            return own_call(self, x, gate)
        return swiglu(gate, mx.fast.rms_norm(x, self.weight, self.eps))

    norm.__call__ = call
    # MLX 0.32.5 keeps the block of its first call; main fixes it at eight with a call of 64 tokens (fix_gated_delta_chunk).
    z = mx.zeros((1, 64, 1, 128), dtype=mx.bfloat16)
    mx.eval(mx.fast.gated_delta_update(z, z, z, mx.zeros((1, 64, 1)), mx.zeros((1, 64, 1), dtype=mx.bfloat16),
                                       mx.zeros((1, 1, 128, 128))))


def run(mx, model, ids, fed, piece, cut=False):
    """Logits after the prompt and after each fed id. No `fed`: greedy."""
    from mlx_lm.models.cache import make_prompt_cache

    cache, lm = make_prompt_cache(model), model.language_model
    end = len(ids) if cut else len(ids) - 1
    for at in range(0, end, piece):
        h = lm.model(mx.array([ids[at:min(at + piece, end)]]), cache)
        mx.eval([c.state for c in cache])
    rows, chosen, t = [], [], ids[-1]
    for n in range(ROWS):
        if n or not cut:
            h = lm.model(mx.array([[t]]), cache)
        h = h[:, -1:, :]
        v = (lm.model.embed_tokens.as_linear(h) if lm.args.tie_word_embeddings else lm.lm_head(h))[0, -1, :].astype(mx.float32)
        mx.eval(v, [c.state for c in cache])
        rows.append(np.array(v))
        t = fed[n] if fed and n < FED else int(np.argmax(rows[-1]))
        chosen.append(t)
    return np.stack(rows), chosen[:FED]


def with_use(bits, f):
    USE.update(gate=bits[0] == "1", rec=bits[1] == "1", out=bits[2] == "1")
    try:
        return f()
    finally:
        USE.update(gate=False, rec=False, out=False)


def feed(ckpt, cases_path, out):
    """The 32 ids fed to every arm: greedy by the float32 reference, so that no arm under test chooses them."""
    mx, model32, _ = models(ckpt, False)
    body = ["PR-IEX-1 G32", "cases_sha256 " + sha(cases_path)]
    for name, ids in read_cases(cases_path).items():
        body += ["case " + name, "fed32 " + " ".join(map(str, run(mx, model32, ids, None, 512)[1])), "end"]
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


def part(ckpt, cases_path, feed_dir, label, out, main_dir):
    mx, model32, model = models(ckpt, True)
    swap(mx)
    for name in ("dt_bias", "A_log"):
        kinds = {str(l.linear_attn[name].dtype) for l in model.layers if l.is_linear}
        print("stored", name, sorted(kinds), flush=True)
    fed_of, name = {}, None
    for line in open(feed_dir + "/fed.txt"):
        head, _, rest = line.strip().partition(" ")
        if head == "case":
            name = rest
        elif head == "fed32":
            fed_of[name] = [int(t) for t in rest.split()]
    b_max, _ = g.bounds_1b(label)
    lines, first = [], True
    for name, ids in read_cases(cases_path).items():
        fed = fed_of[name]

        def bound_runs(r):
            # As reference.py mlx3: O in one pass, S token by token from the start.
            o = np.array(model(mx.array([ids + fed]))[0, len(ids) - 1:, :].astype(mx.float32))
            return fast_ref(r, run(mx, model, ids, fed, 1)[0], o), o

        r = np.array(model32(mx.array([ids + fed]))[0, len(ids) - 1:, :].astype(mx.float32))
        q, o = bound_runs(r)
        # The same bound made from main's gate, rec and out. It is read beside the judge's and replaces nothing.
        q2, _ = with_use("111", lambda: bound_runs(r))
        arms = {a: with_use(a[1:], lambda: run(mx, model, ids, fed, 64, a[0] == "1"))[0] for a in ARMS}
        arms["main"] = np.fromfile("%s/ours-%s.f32" % (main_dir, name), dtype="<f4").reshape(ROWS, -1)
        if first:
            same_as_judge(arms["0000"], r, run(mx, model, ids, fed, 1)[0], o, q, b_max)
        for a, x in arms.items():
            worst, _ = fast(x, q, b_max)
            mean = np.abs(np.take_along_axis(x.astype(np.float64), q["heads"], 1) - q["top"]).mean(1)
            for n in range(ROWS):
                lines.append("%s\t%s\t%d\t%s\t%.17g\t%.17g\t%.17g\t%.17g\t%d%d" % (
                    label, name, n, a, worst[n], q["d"][n], q2["d"][n], mean[n],
                    np.array_equal(x[n], arms["main"][n]), np.array_equal(x[n], arms["0000"][n])))
        first = False
        mx.clear_cache()
    open(out, "a").write("\n".join(lines) + "\n")
    print("part", label, cases_path, "held to the judge on its first case", flush=True)


def read(paths, machinery=False):
    """The reading fixed in PREREG.txt. `machinery`: only which arms equal main and mlx-lm, no error and no miss."""
    rows = {}
    for line in (l for p in paths for l in open(p)):
        label, name, pos, arm, worst, d, d2, mean, same = line.rstrip("\n").split("\t")
        rows.setdefault((label, name), {}).setdefault(arm, {})[int(pos)] = (float(worst), float(d), float(d2), float(mean), same)
    arms = ARMS + ["main"]
    assert all(sorted(c) == sorted(arms) and all(len(v) == ROWS for v in c.values()) for c in rows.values())
    keys = sorted(rows)
    label = np.array([k[0] for k in keys])
    at = {a: np.array([[rows[k][a][n][:4] for n in range(ROWS)] for k in keys]) for a in arms}
    same = {a: np.array([[[c == "1" for c in rows[k][a][n][4]] for n in range(ROWS)] for k in keys]) for a in arms}
    for part in sorted(set(label)) + ["both"]:
        i = np.flatnonzero((label == part) | (part == "both"))
        print("%s: %d prompts, %d positions an arm" % (part, i.size, i.size * ROWS))
        for a in arms:
            s = same[a][i]
            print("  %-5s bits of main at %.4f of positions (at the first %.4f), of mlx-lm at %.4f" % (
                a, s[:, :, 0].mean(), s[:, 0, 0].mean(), s[:, :, 1].mean()))
        if machinery:
            continue
        rng = np.random.default_rng(20261228)
        names = sorted({keys[j][1] for j in i})
        group = np.array([names.index(keys[j][1]) for j in i])
        w = rng.multinomial(len(names), [1 / len(names)] * len(names), size=10000)[:, group]

        def ratio(x):
            return "%.4f (%.4f to %.4f)" % (np.exp(x.mean()), *np.exp(np.quantile(w @ x / w.sum(1), (0.05 / 8, 1 - 0.05 / 8))))

        for m, what in ((0, "worst of 64"), (3, "mean of 64")):
            log = {a: np.log(np.maximum(at[a][i][:, :, m], 1e-12)) for a in arms}
            for span, cols in (("all", slice(None)), ("first", slice(0, 1)), ("later", slice(1, None))):
                for f, name in enumerate(("cut", "gate", "rec", "out")):
                    diff = sum((1 if a[f] == "1" else -1) * log[a] for a in ARMS) / 4
                    print("  %s, %s positions: %s %s" % (what, span, name, ratio(diff[:, cols].mean(1))))
                for x, y in (("1111", "0000"), ("main", "1111"), ("main", "0000")):
                    print("  %s, %s positions: %s over %s %s" % (what, span, x, y, ratio((log[x] - log[y])[:, cols].mean(1))))
        for b, what in ((1, "the judge's bound"), (2, "the bound of main's gate, rec and out")):
            miss = {a: (at[a][i][:, :, 0] > 2 * at[a][i][:, :, b]).sum(1) for a in arms}
            print("  misses by %s: %s" % (what, " ".join("%s %d" % (a, miss[a].sum()) for a in arms)))
            for x, y in (("main", "0000"), ("1111", "0000")):
                q = np.quantile((w @ miss[x] + 0.5) / (w @ miss[y] + 0.5), (0.025, 0.975))
                print("    %s over %s %.3f (95 %%: %.3f to %.3f)" % (x, y, (miss[x].sum() + 0.5) / (miss[y].sum() + 0.5), *q))


if __name__ == "__main__":
    a = sys.argv[2:]
    {"prompts": lambda: prompts(a[0], a[1], a[2], int(a[3]), int(a[4])), "feed": lambda: feed(*a), "part": lambda: part(*a),
     "machinery": lambda: read(a, True), "read": lambda: read(a)}[sys.argv[1]]()
