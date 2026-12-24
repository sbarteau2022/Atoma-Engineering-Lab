#!/usr/bin/env python3
"""TPPE in place of RoPE inside the served Qwen checkpoint: what it does to the model's next-token loss.

Provenance: written in this repository (2026-12-23). The TPPE angles and radial gain follow the frozen spec arm
multiscale_spiral_v3 as implemented in Rust-TS-Tokio-Inference-Engine native/rt/rt_position.cpp (read, not copied).

The checkpoint was trained with RoPE and is not changed. Only the position transform of the full-attention layers is
exchanged, in mlx-lm. No training, so this measures the cost of the exchange, never which encoding is better.

Arms: rope    mlx-lm as published (control)
      rope_f  the same angles through this file's transform (must equal rope: checks the transform)
      tppe    TPPE angles and radial gain 1 + 0.05 rho
      tppe_a  TPPE angles alone, gain 1
      none    no rotation at all (the floor: attention without position)

Written before any run:
  P1 rope_f equals rope to 0.001 nats on every text.
  P2 tppe has a higher mean loss than rope on every text, by at least 0.05 nats.
  P3 on a passage given twice, the second copy's loss rises by at least 0.5 nats: finding an earlier place in the text
     is what the trained rotation is used for.
  P4 tppe and tppe_a are within 0.05 nats: the angles matter, not the gain.
If P2 or P3 fails, the swap costs this checkpoint less than thought and a longer test is worth running.

    tppe_swap.py <model dir> <arm> <text file>... (each text: its first WINDOW tokens; and COPY tokens given twice)

WINDOW and COPY are 1024 and 384, the lengths P1 to P4 were written for. TPPE_WINDOW and TPPE_COPY in the environment
set other lengths (added after the first run, for the 4096-token run; its predictions are in
evidence/review/toroidal-frozen-r22.txt). Each line also carries the loss by quarter of the window; with TPPE_TOP_OUT
set to a file, the model's top token at every position is appended there, one JSON line a text, so that two arms can be
compared token by token.
"""
import json
import math
import os
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

WINDOW, COPY = int(os.environ.get("TPPE_WINDOW", 1024)), int(os.environ.get("TPPE_COPY", 384))
HEAD_ROWS = 512  # rows of logits held at once: the vocabulary is wide, and 4096 rows of it do not fit a 15 GB GPU


def tppe_points(n):
    """theta_fast, theta_slow and rho at positions 0..n-1: frozen constants, zero drives, linear_log_v1 span 0.01."""
    fast = slow = 0.0
    out = []
    for _ in range(n):
        w = (fast + slow) / math.tau
        rho = math.tanh(0.01 * (0.35 * w + 0.65 * math.log1p(w)) / 2)
        out.append((fast, slow, rho))
        s = math.sin(fast - 2 * slow)
        fast, slow = fast + 0.1 - 0.3 * s, slow + 0.05 + 0.15 * s
    return out


class Position(nn.Module):
    """Rotates the first `dims` of a head, half split as Qwen's, by a table of angles."""

    def __init__(self, dims, theta, arm, n):
        super().__init__()
        half = dims // 2
        pts = tppe_points(n)
        if arm == "rope_f":
            ang = [[p * theta ** (-2 * i / dims) for i in range(half)] for p in range(n)]
        else:
            up = (half + 1) // 2
            f = [10000.0 ** (-(i // 2) / up) for i in range(half)]
            ang = [[(a if i % 2 == 0 else b) * f[i] for i in range(half)] for a, b, _ in pts]
        gain = [1 + 0.05 * r if arm == "tppe" else 1.0 for _, _, r in pts]
        self._half, self._dims, self._arm = half, dims, arm
        self._c = mx.array([[g * math.cos(a) for a in row] for g, row in zip(gain, ang)])
        self._s = mx.array([[g * math.sin(a) for a in row] for g, row in zip(gain, ang)])

    def __call__(self, x, offset=0):
        if self._arm == "none":
            return x
        n, h = x.shape[-2], self._half
        c, s = self._c[offset : offset + n], self._s[offset : offset + n]
        y = x.astype(mx.float32)
        a, b = y[..., :h], y[..., h : 2 * h]
        return mx.concatenate([a * c - b * s, b * c + a * s, y[..., 2 * h :]], -1).astype(x.dtype)


def loss(model, ids):
    """Per position: the loss of the next token, and the model's top token. The same numbers as model(ids)."""
    lm = model.language_model
    if lm.sharding_group is not None:
        raise SystemExit("tppe_swap does not run a sharded model")
    h = lm.model(mx.array([ids[:-1]]))[0]
    mx.eval(h)
    gold, out, top = mx.array(ids[1:]), [], []
    for r in range(0, h.shape[0], HEAD_ROWS):
        x = h[r : r + HEAD_ROWS]
        logits = (lm.model.embed_tokens.as_linear(x) if lm.args.tie_word_embeddings else lm.lm_head(x)).astype(mx.float32)
        l, t = nn.losses.cross_entropy(logits, gold[r : r + HEAD_ROWS]), mx.argmax(logits, axis=-1)
        mx.eval(l, t)
        out += l.tolist()
        top += t.tolist()
    return out, top


def main():
    path, arm, texts = sys.argv[1], sys.argv[2], sys.argv[3:]
    print(mx.default_device(), file=sys.stderr)
    model, tok = load(path)
    swapped = 0
    for layer in model.layers:
        if not layer.is_linear:
            r = layer.self_attn.rope
            assert isinstance(r, nn.RoPE) and not r.traditional and r.scale == 1.0
            if arm != "rope":
                layer.self_attn.rope = Position(r.dims, r.base, arm, max(WINDOW, 2 * COPY))
            swapped += 1
    for t in texts:
        ids = tok.encode(open(t, encoding="utf-8").read(200_000))
        assert len(ids) >= WINDOW
        a, top = loss(model, ids[:WINDOW])
        b, _ = loss(model, ids[:COPY] * 2)
        q = len(a) // 4
        right = sum(x == y for x, y in zip(top, ids[1:WINDOW]))
        print(json.dumps({"arm": arm, "text": t.split("/")[-1], "layers": swapped, "tokens": len(a),
                          "loss": sum(a) / len(a), "first": sum(b[: COPY - 1]) / (COPY - 1),
                          "second": sum(b[COPY:]) / len(b[COPY:]),
                          "loss_by_quarter": [sum(a[i * q : (i + 1) * q]) / q for i in range(4)],
                          "top_token_right": right / len(a), "window": WINDOW, "copy": COPY}), flush=True)
        if os.environ.get("TPPE_TOP_OUT"):
            with open(os.environ["TPPE_TOP_OUT"], "a", encoding="utf-8") as f:
                f.write(json.dumps({"arm": arm, "text": t.split("/")[-1], "window": WINDOW, "top": top}) + "\n")


if __name__ == "__main__":
    main()
