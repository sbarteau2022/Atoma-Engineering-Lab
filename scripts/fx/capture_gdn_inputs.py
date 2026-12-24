"""Capture the inputs of every gated-delta layer from a float32 forward pass (PR-FX-ACC-1, H-FX-3 on checkpoint
activations; ONE_MIND.md section 3.4.5.5).

Usage: python -I -B capture_gdn_inputs.py <checkpoint dir> <text file> <tokens> <out dir>

The checkpoint is loaded with mlx-lm and every floating-point parameter is cast to float32 (as R32 in
sandbox/mlx-executor/parity/reference.py). The first <tokens> ids of the text, tokenized by the checkpoint's own
tokenizer with no template, go through the model in one pass. For each gated-delta layer, in order, the four
projections of its input (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b) are written to <out dir>/layer-<i>.f32 as
float32, little-endian, [tokens][cd + Hv*Dv + Hv + Hv] (cd = 2*Hk*Dk + Hv*Dv), in that order: qkv, z, a, b. The
layer's own weights are written beside it as <out dir>/layer-<i>.w: conv1d [cd][K] as bf16 bits, the gated norm
weight [Dv] as bf16 bits, A_log [Hv] and dt_bias [Hv] as float32 bits, each widened or narrowed exactly (the
checkpoint holds them in these types; a value that does not survive the round trip is refused). <out dir>/meta.txt
holds the shapes, eps, ids sha256 and the text's sha256.

Python reads the checkpoint and runs mlx-lm only. Nothing here is inside the model boundary.

Provenance: written in this repository (2026-12-23, PR-FX-ACC-1, ONE_MIND.md 3.4.5.5). No source counterpart.
"""
import hashlib
import os
import struct
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_lm import load


def bf16_bits(a):
    """float32 values that must be exact bf16 values, as uint16 bits."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    u = a.view(np.uint32)
    if np.any(u & 0xFFFF):
        raise SystemExit("a weight is not a bf16 value")
    return (u >> 16).astype(np.uint16)


def main():
    ckpt, text_path, n_tok, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    os.makedirs(out, exist_ok=True)
    model, tok = load(ckpt)
    # The norm/conv/decay weights as the checkpoint holds them, before the float32 cast.
    layers = model.language_model.model.layers if hasattr(model, "language_model") else model.model.layers
    kept = []
    for i, layer in enumerate(layers):
        if not getattr(layer, "is_linear", False):
            continue
        g = layer.linear_attn
        kept.append((i, g))
        conv = np.array(g.conv1d.weight.astype(mx.float32))  # [cd, K, 1]
        cd, K = conv.shape[0], conv.shape[1]
        with open(os.path.join(out, "layer-%02d.w" % i), "wb") as f:
            f.write(bf16_bits(conv.reshape(cd, K)).tobytes())
            f.write(bf16_bits(np.array(g.norm.weight.astype(mx.float32))).tobytes())
            for name in ("A_log", "dt_bias"):
                v = np.array(getattr(g, name).astype(mx.float32))  # bf16 or float32 widen exactly
                f.write(np.ascontiguousarray(v, dtype=np.float32).tobytes())
    model.update(
        tree_map(lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p, model.parameters())
    )
    mx.eval(model.parameters())

    text = open(text_path, encoding="utf-8").read()
    ids = tok.encode(text)[:n_tok]
    if len(ids) != n_tok:
        raise SystemExit("the text gives %d ids, fewer than %d" % (len(ids), n_tok))

    files = {}
    for i, g in kept:
        files[i] = open(os.path.join(out, "layer-%02d.f32" % i), "wb")

    captured = []

    def wrap(i, g):
        orig = g.__call__

        def call(inputs, mask=None, cache=None):
            parts = [g.in_proj_qkv(inputs), g.in_proj_z(inputs), g.in_proj_a(inputs), g.in_proj_b(inputs)]
            captured.append((i, mx.concatenate([p.astype(mx.float32) for p in parts], axis=-1)))
            return orig(inputs, mask=mask, cache=cache)

        return call

    # mlx.nn modules dispatch through the class, so patch per instance through a subclass.
    for i, g in kept:
        base = type(g)
        call = wrap(i, g)
        g.__class__ = type("Captured" + base.__name__, (base,), {"__call__": lambda self, *a, _c=call, **k: _c(*a, **k)})

    # The backbone only: the gated-delta inputs need no logits (4,096 x the vocabulary would not fit in memory).
    backbone = model.language_model.model if hasattr(model, "language_model") else model.model
    hidden = backbone(mx.array([ids]))
    mx.eval(hidden, *[c for _, c in captured])
    for i, c in captured:
        files[i].write(np.ascontiguousarray(np.array(c[0]), dtype="<f4").tobytes())
    for f in files.values():
        f.close()

    i0, g0 = kept[0]
    cfg = model.args.text_config if hasattr(model.args, "text_config") else model.args
    tc = cfg if isinstance(cfg, dict) else vars(cfg)
    meta = [
        "PR-FX-ACC-1 gdn inputs",
        "checkpoint %s" % os.path.basename(os.path.normpath(ckpt)),
        "text_sha256 %s" % hashlib.sha256(open(text_path, "rb").read()).hexdigest(),
        "tokens %d" % n_tok,
        "ids_sha256 %s" % hashlib.sha256(struct.pack("<%di" % len(ids), *ids)).hexdigest(),
        "layers %s" % " ".join(str(i) for i, _ in kept),
        "Hk %d Hv %d Dk %d Dv %d K %d" % (g0.num_k_heads, g0.num_v_heads, g0.head_k_dim, g0.head_v_dim,
                                           g0.conv_kernel_size),
        "rms_eps %.9g" % g0.layer_norm_epsilon,
        "l2_eps %.9g" % 1e-6,
        "forward float32, one pass, mlx %s" % mx.__version__,
    ]
    open(os.path.join(out, "meta.txt"), "w").write("\n".join(meta) + "\n")
    print("\n".join(meta))


if __name__ == "__main__":
    main()
