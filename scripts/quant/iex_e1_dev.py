"""Property E1 of PR-IEX-1 on the development texts, before mlx-lm is back: the GPU side.

Provenance: written in this repository (2026-12-16) for PR-IEX-1's "Before the first run". Consumer: iex_e1_check.py,
which recomputes every sum on the CPU.

Usage: python -I -B iex_e1_dev.py <checkpoint dir> <pack dir> <cases file> <X16|X8> <out dir> <case> ...

This is not the model: without mlx-lm the layers cannot be run one after the other, so only layer 0's own input
projections get the input they would get in the model. Every other matrix gets real numbers of the right width, made
from the text with the checkpoint's own tensors:

    e = embedding of the case's ids (beta m c rows)        h = RMS norm of e with the layer's own norm weight
    in_proj_*, q/k/v_proj, gate_proj, up_proj, head        h
    down_proj                                              silu(gate_proj(h)) * up_proj(h), as in the model's MLP
    linear_attn.out_proj                                   silu(in_proj_z(h)), the gate the model multiplies by
    self_attn.o_proj                                       sigmoid(second half of q_proj(h)), likewise

Writes calls.txt and inputs.bin: per call the INT8 input and s, and the SHA-256 of the int32 sums and of y.
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from iex_linear import ExactLinear

WIDTH = {"X16": 16, "X8": 8}
PREFIX = "model.language_model."


def stop(text):
    print("iex_e1_dev: " + text)
    raise SystemExit(2)


def read_cases(path):
    cases, name = {}, None
    for line in open(path, encoding="utf-8"):
        f = line.split()
        if f and f[0] == "case":
            name = f[1]
        elif f and f[0] == "ids":
            cases[name] = [int(v) for v in f[2:]]
            if len(cases[name]) != int(f[1]):
                stop("case %s does not hold the ids it states" % name)
    return cases


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    if len(sys.argv) < 7:
        stop("usage: iex_e1_dev.py <checkpoint dir> <pack dir> <cases file> <X16|X8> <out dir> <case> ...")
    ckpt, pack, cases_path, arm, out = sys.argv[1:6]
    cases = read_cases(cases_path)
    for c in sys.argv[6:]:
        if c not in cases:
            stop("no case %s" % c)
    if os.path.exists(out):
        stop("the output folder exists (%s)" % out)
    pack_path = "%s/%s.safetensors" % (pack, arm)
    packed = mx.load(pack_path)
    floats = {}
    for f in sorted(os.listdir(ckpt)):
        if f.endswith(".safetensors"):
            floats.update(mx.load(ckpt + "/" + f))
    os.makedirs(out)
    inputs = open(out + "/inputs.bin", "wb")
    weights = hashlib.sha256()
    with open(pack_path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            weights.update(b)
    lines = ["PR-IEX-1 E1 development run, stand-in inputs", "arm %s activations int8" % arm,
             "weights_sha256 " + weights.hexdigest(), "mlx %s device %s" % (mx.__version__, mx.default_device())]

    def linear(name, case, x):
        parts = [np.array(packed.pop("%s.%s" % (name, p)) if last else packed["%s.%s" % (name, p)])
                 for p in ("codes", "mults", "beta")]

        def record(q, s, total, y):
            mx.eval(q, s, total, y)
            q, s, total, y = (np.array(v) for v in (q, s, total, y))
            at = inputs.tell()
            inputs.write(np.ascontiguousarray(q).tobytes())
            inputs.write(np.ascontiguousarray(s).tobytes())
            lines.append("call %s %s rows %d cols %d at %d sums %s y %s" % (
                name, case, q.shape[0], q.shape[1], at, sha(total), sha(y)))

        layer = ExactLinear(*parts, WIDTH[arm], record)
        y = layer(x)
        mx.eval(y)
        return y

    head = PREFIX + "embed_tokens.weight"
    embed = ExactLinear(*(np.array(packed["%s.%s" % (head, p)]) for p in ("codes", "mults", "beta")), WIDTH[arm])
    rows = {c: embed.beta[mx.array(cases[c])][:, None] * embed.mc[mx.array(cases[c])].astype(mx.float32)
            for c in sys.argv[6:]}
    mx.eval(list(rows.values()))
    del embed
    names = sorted({n.rsplit(".", 1)[0] for n in packed})
    todo = set(names)
    layers = 1 + max(int(n.split(".")[3]) for n in names if ".layers." in n)

    def norm(x, name):
        # The original checkpoint stores these norms less 1 (rt_mlx_model_executor.cpp, kShifted).
        return mx.fast.rms_norm(x, floats[name].astype(mx.float32) + 1, 1e-6)

    for i in range(layers):
        p = "%slayers.%d." % (PREFIX, i)
        for n, (case, e) in enumerate(rows.items()):
            last = n == len(rows) - 1
            h = norm(e, p + "input_layernorm.weight")
            if p + "self_attn.q_proj.weight" in todo:
                both = linear(p + "self_attn.q_proj.weight", case, h)
                linear(p + "self_attn.k_proj.weight", case, h)
                linear(p + "self_attn.v_proj.weight", case, h)
                linear(p + "self_attn.o_proj.weight", case, mx.sigmoid(both[:, both.shape[1] // 2:]))
            else:
                z = linear(p + "linear_attn.in_proj_z.weight", case, h)
                for part in ("qkv", "a", "b"):
                    linear("%slinear_attn.in_proj_%s.weight" % (p, part), case, h)
                linear(p + "linear_attn.out_proj.weight", case, nn.silu(z))
            h = norm(e, p + "post_attention_layernorm.weight")
            gate = linear(p + "mlp.gate_proj.weight", case, h)
            up = linear(p + "mlp.up_proj.weight", case, h)
            linear(p + "mlp.down_proj.weight", case, nn.silu(gate) * up)
            mx.clear_cache()
    for n, (case, e) in enumerate(rows.items()):
        last = n == len(rows) - 1
        linear(head, case, norm(e, PREFIX + "norm.weight"))
    if packed:
        stop("packed matrices that were never called: %s" % sorted(packed)[:3])
    inputs.close()
    lines.append("inputs_sha256 " + hashlib.sha256(open(out + "/inputs.bin", "rb").read()).hexdigest())
    open(out + "/calls.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("iex_e1_dev: %s, %d calls" % (arm, sum(x.startswith("call ") for x in lines)))


main()
