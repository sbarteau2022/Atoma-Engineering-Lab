"""Reference side of the forward-pass parity (evidence/intake/mlx-executor/parity/CRITERION.txt).

Usage: python -I reference.py <checkpoint dir> <template reference.txt> <prompt p1 file>
                              <tokenizer dir> <out dir> <label>
Writes <out dir>/<label>-reference.txt and <out dir>/<label>-<case>.f32 (the full logits).
"""
import hashlib
import struct
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def template_ids(path, case):
    lines = open(path, encoding="utf-8").read().splitlines()
    i = lines.index("case " + case)
    for line in lines[i:]:
        if line.startswith("ids "):
            parts = line.split()
            n = int(parts[1])
            ids = [int(x) for x in parts[2:]]
            assert len(ids) == n, case
            return ids
    raise SystemExit("no ids for " + case)


def last_logits_one_pass(model, ids):
    out = model(mx.array([ids]))
    v = out[0, -1, :].astype(mx.float32)
    mx.eval(v)
    return v


def last_logits_stepwise(model, ids):
    cache = make_prompt_cache(model)
    v = None
    for t in ids:
        out = model(mx.array([[t]]), cache=cache)
        v = out[0, -1, :].astype(mx.float32)
        mx.eval(v)
    return v, cache


def greedy_after(model, ids, n, stepwise):
    cache = make_prompt_cache(model)
    if stepwise:
        for t in ids:
            out = model(mx.array([[t]]), cache=cache)
            mx.eval(out)
    else:
        out = model(mx.array([ids]), cache=cache)
    toks = []
    for _ in range(n):
        t = int(mx.argmax(out[0, -1, :]).item())
        toks.append(t)
        out = model(mx.array([[t]]), cache=cache)
    return toks


def main():
    ckpt, tpl, p1, tokdir, outdir, label = sys.argv[1:7]
    model, _ = load(ckpt)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokdir)
    p1_ids = tok(open(p1, encoding="utf-8").read(), add_special_tokens=False)["input_ids"]
    cases = [
        ("chat-b02", template_ids(tpl, "b02-user-only-generation-prompt")),
        ("chat-b04", None),
        ("p1-64", p1_ids[:64]),
        ("p1-256", p1_ids[:256]),
        ("p1-1024", p1_ids[:1024]),
        ("one", [248045]),
    ]
    names = [l[5:] for l in open(tpl, encoding="utf-8").read().splitlines() if l.startswith("case b04")]
    assert len(names) == 1, names
    cases[1] = ("chat-b04", template_ids(tpl, names[0]))

    lines = [
        "reference for the forward-pass parity; see CRITERION.txt",
        "checkpoint_label " + label,
        "p1_ids_total %d" % len(p1_ids),
    ]
    noise = 0.0
    for name, ids in cases:
        a = last_logits_one_pass(model, ids)
        b, _ = last_logits_stepwise(model, ids)
        d = float(mx.max(mx.abs(a - b)).item())
        noise = max(noise, d)
        raw = bytes(memoryview(a))
        assert len(raw) == 4 * a.shape[0]
        open("%s/%s-%s.f32" % (outdir, label, name), "wb").write(raw)
        top = mx.argsort(-a)[:64]
        mx.eval(top)
        top = [int(x) for x in top.tolist()]
        vals = struct.unpack("<%df" % a.shape[0], raw)
        g1 = greedy_after(model, ids, 32, False)
        g2 = greedy_after(model, ids, 32, True)
        lines.append("case " + name)
        lines.append("ids %d %s" % (len(ids), " ".join(map(str, ids))))
        lines.append("vocab %d" % a.shape[0])
        lines.append("argmax %d" % int(mx.argmax(a).item()))
        lines.append("argmax_stepwise %d" % int(mx.argmax(b).item()))
        lines.append("self_difference %.9g" % d)
        lines.append("logits_sha256 " + hashlib.sha256(raw).hexdigest())
        lines.append("top64 " + " ".join("%d:%.6f" % (i, vals[i]) for i in top))
        lines.append("greedy32 " + " ".join(map(str, g1)))
        lines.append("greedy32_stepwise " + " ".join(map(str, g2)))
        lines.append("greedy_self_agree %s" % ("yes" if g1 == g2 else "no"))
        lines.append("end")
    lines.append("N %.9g" % noise)
    lines.append("T %.9g" % (4.0 * noise))
    open("%s/%s-reference.txt" % (outdir, label), "w").write("\n".join(lines) + "\n")
    print("cases=%d N=%.9g T=%.9g" % (len(cases), noise, 4.0 * noise))


main()
