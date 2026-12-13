"""Reference side of the forward-pass parity (PR-MLX-1 in ONE_MIND.md, section 6;
evidence/intake/mlx-executor/parity/CRITERION.txt).

Usage: python -I reference.py <checkpoint dir> <template reference.txt> <prompt p1 file>
                              <tokenizer dir> <out dir> <label>
Writes <out dir>/<label>-reference.txt, and per case <label>-<case>.S.f32 (the stepwise
bf16 computation, 33 positions x vocab float32) and <label>-<case>.R32.f32 (the float32
computation, same layout).

Per case there are 33 compared positions: position 0 is the last position of the case, and
position j (1..32) is the position after feeding the j-th of the reference's stepwise greedy
ids. Three computations give logits at each:
  S    token by token through the reference's cache (the case, then the 32 ids)
  O    one pass over the case followed by the same 32 ids
  R32  one pass, every floating-point parameter cast to float32
"""
import hashlib
import sys

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

FED = 32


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


def stepwise(model, ids):
    """Logits after every fed token of the case's tail and of the 32 greedy ids. Returns
    (rows [33, vocab] float32, greedy ids)."""
    cache = make_prompt_cache(model)
    v = None
    for t in ids:
        out = model(mx.array([[t]]), cache=cache)
        v = out[0, -1, :].astype(mx.float32)
        mx.eval(v)
    rows = [v]
    fed = []
    for _ in range(FED):
        t = int(mx.argmax(rows[-1]).item())
        fed.append(t)
        out = model(mx.array([[t]]), cache=cache)
        v = out[0, -1, :].astype(mx.float32)
        mx.eval(v)
        rows.append(v)
    s = mx.stack(rows)
    mx.eval(s)
    return s, fed


def one_pass(model, ids, fed):
    out = model(mx.array([ids + fed]))
    v = out[0, len(ids) - 1 :, :].astype(mx.float32)
    mx.eval(v)
    assert v.shape[0] == FED + 1
    return v


def greedy_prefill_then_steps(model, ids, n):
    cache = make_prompt_cache(model)
    out = model(mx.array([ids]), cache=cache)
    toks = []
    for _ in range(n):
        t = int(mx.argmax(out[0, -1, :]).item())
        toks.append(t)
        out = model(mx.array([[t]]), cache=cache)
    return toks


def top(v, k):
    idx = mx.argsort(-v)[:k]
    mx.eval(idx)
    return [int(x) for x in idx.tolist()]


def main():
    ckpt, tpl, p1, tokdir, outdir, label = sys.argv[1:7]
    model, _ = load(ckpt)
    model32, _ = load(ckpt)
    model32.update(
        tree_map(
            lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p,
            model32.parameters(),
        )
    )
    mx.eval(model32.parameters())
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokdir)
    p1_ids = tok(open(p1, encoding="utf-8").read(), add_special_tokens=False)["input_ids"]
    names = [l[5:] for l in open(tpl, encoding="utf-8").read().splitlines() if l.startswith("case b04")]
    assert len(names) == 1, names
    cases = [
        ("chat-b02", template_ids(tpl, "b02-user-only-generation-prompt")),
        ("chat-b04", template_ids(tpl, names[0])),
        ("p1-64", p1_ids[:64]),
        ("p1-256", p1_ids[:256]),
        ("p1-1024", p1_ids[:1024]),
        ("one", [248045]),
    ]
    lines = [
        "reference for the forward-pass parity; see PR-MLX-1 and CRITERION.txt",
        "checkpoint_label " + label,
        "p1_ids_total %d" % len(p1_ids),
        "positions_per_case %d" % (FED + 1),
    ]
    big_n = 0.0
    big_m = 0.0
    r32_dtype = None
    for name, ids in cases:
        s, fed = stepwise(model, ids)
        o = one_pass(model, ids, fed)
        out32 = model32(mx.array([ids + fed]))
        r32_dtype = str(out32.dtype)
        r = out32[0, len(ids) - 1 :, :].astype(mx.float32)
        mx.eval(r)
        d_max = mx.max(mx.abs(s - o), axis=1)
        d_mean = mx.mean(mx.abs(s - o), axis=1)
        e_s = mx.mean(mx.abs(s - r), axis=1)
        e_o = mx.mean(mx.abs(o - r), axis=1)
        mx.eval(d_max, d_mean, e_s, e_o)
        d_max, d_mean = d_max.tolist(), d_mean.tolist()
        e_s, e_o = e_s.tolist(), e_o.tolist()
        raw_s = bytes(memoryview(s))
        raw_r = bytes(memoryview(r))
        vocab = s.shape[1]
        assert len(raw_s) == 4 * (FED + 1) * vocab
        open("%s/%s-%s.S.f32" % (outdir, label, name), "wb").write(raw_s)
        open("%s/%s-%s.R32.f32" % (outdir, label, name), "wb").write(raw_r)
        g1 = greedy_prefill_then_steps(model, ids, FED)
        lines.append("case " + name)
        lines.append("ids %d %s" % (len(ids), " ".join(map(str, ids))))
        lines.append("vocab %d" % vocab)
        lines.append("fed32 " + " ".join(map(str, fed)))
        lines.append("greedy32 " + " ".join(map(str, g1)))
        lines.append("greedy32_stepwise " + " ".join(map(str, fed)))
        lines.append("greedy_self_agree %s" % ("yes" if g1 == fed else "no"))
        lines.append("S_sha256 " + hashlib.sha256(raw_s).hexdigest())
        lines.append("R32_sha256 " + hashlib.sha256(raw_r).hexdigest())
        for j in range(FED + 1):
            ts = top(s[j], 10)
            to = top(o[j], 10)
            gap = float((s[j][ts[0]] - s[j][ts[1]]).item())
            near = gap <= 2.0 * d_max[j]
            both = len(set(ts) & set(to))
            big_n = max(big_n, d_max[j])
            big_m = max(big_m, d_mean[j])
            lines.append(
                "pos %d argmax %d second %d gap %.9g self_max %.9g self_mean %.9g near_tie %s "
                "argmax_one_pass %d top10 %s top10_self_common %d top10_self_ok %s "
                "E_S %.9g E_O %.9g E_ref %.9g"
                % (
                    j, ts[0], ts[1], gap, d_max[j], d_mean[j], "yes" if near else "no",
                    to[0], ",".join(map(str, ts)), both, "yes" if both >= 9 else "no",
                    e_s[j], e_o[j], max(e_s[j], e_o[j]),
                )
            )
        lines.append("end")
        del s, o, r, out32
        mx.clear_cache()
    lines.append("R32_output_dtype " + r32_dtype)
    lines.append("N %.9g" % big_n)
    lines.append("T %.9g" % (4.0 * big_n))
    lines.append("M %.9g" % big_m)
    lines.append("M4 %.9g" % (4.0 * big_m))
    open("%s/%s-reference.txt" % (outdir, label), "w").write("\n".join(lines) + "\n")
    print("cases=%d positions=%d N=%.9g T=%.9g M=%.9g R32=%s" % (len(cases), len(cases) * (FED + 1), big_n, 4.0 * big_n, big_m, r32_dtype))


main()
